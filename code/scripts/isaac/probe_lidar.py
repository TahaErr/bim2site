"""The probe of Isaac Sim 6.2's RTX LiDAR, the D455's second render product and moving captures (M4 Task 12, GPU).

The probe builds a small stage in memory (a floor, a flat wall whose face lies 4.000 m in front of the sensors, a
labelled box column and a ring of four walls 8 m away in plan, so that every beam above the floor meets a surface,
each with its class label), authors the VLP-16, the LMS111 and the OS0-32 with isaacsim.sensors.experimental.rtx's
Lidar and lidar_model.omni_attributes (every noise attribute 0, aux output level FULL) and a second camera with the
D455's intrinsics, plays the timeline and reads the GenericModelOutput and the StableIdMap of each LiDAR and the depth
and labels of the camera. The engine-free evaluators below judge what was captured; a FAIL is a finding for the lead,
never a reason to change a check.

Each sweep's returns are placed on lidar_model.beam_table's beams as they arrive (place_beams): by the column of their
time (tick_from_time, tick_to_column), the returns with a time first; a hit left over by its direction; the misses
left over by elimination onto the beams still free (a sector's returns at its edges came without a time in run 7).

Checks: 1 a full VLP-16 sweep (16 channels, 1800 ticks, hits and misses kept, each return with its channel, tick, time
offset and hit normal, every field as long as the sweep); 2 wall returns within 1 mm of the true range for the three
LiDARs; 3 object ids mapped to their prims for at least 99.9 % of the wall and column returns; 4 two sweeps at one pose
equal bit for bit (points' bytes, raw object ids and prims); 5 the timeline steps per sweep and whether each sweep maps
onto its beams (stated); 6 a sensor moving along the wall's normal at 1 m/s: with Motion BVH, ranges shifted by its
travel at each return's time within 5 mm (decision 'bvh'); in every run, a statement of the pose its returns were cast
from (motion_statement: held for the sweep, stepped per frame or continuous), which gives the motion decision; 7 the
D455 product's depth of 4.000 m within 1 mm at the wall's centre, the wall's edges at the columns its field of view
gives and the class ids; 8 what the label product's first capture after a camera move shows (kept, previous or other)
and that the settle capture gives the kept pose; 9 after a pose step, the share of each held sweep's wall returns from
the new pose (check_step); 10 every LiDAR's last sweep maps one to one onto its beam table, with each hit at its beam's
direction within 0.01 deg (check_beams).

Interface (engine-free): probe_stage() -> {sensor, wall_x, prims [{name, path, centre, size, class}]}; prim(stage,
name); check_counts(sweep, channels, ticks), check_ranges(sweep, stage, tol), check_ids(sweep, stage, share),
check_repeat(a, b), check_motion(sweep, stage, speed, tol), check_d455(depth, sem, k, stage),
check_first_capture(first, settle, new, old), check_beams(sweep, table, tol_deg), check_step(held, stage, travel,
tol) -> {ok, numbers}; motion_statement(sweep, stage, speed, tol) -> numbers with 'follows'; synthetic_d455(stage, k)
-> (depth, sem); tick_to_column(ticks, step, h_fov) and tick_from_time(time_offset_ns, channel, fire_ns, rate_hz,
ticks_per_turn) -> int64 arrays; lidar_fire_times(prof) -> list; add_columns(sweep, prof) and place_beams(sweep,
table, tol_deg) -> the sweep with its columns; make_record(run, settings, checks, decisions, files, code,
versions=None) -> the record; MOTION_DECISIONS. A sweep is a dict of per-return arrays x, y, z (sensor frame), hit,
channel, tick, time_offset_ns, normal, prim, obj_id and, once placed, column with 'placement'.

Run: PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/probe_lidar.py --run N [--motion-bvh], after the
lead's GPU check. Outputs: m4_folder('probe', 'run_N') with lidar_<name>.npz and lidar_vlp16_moving_<i>.npz
(lidar_model.RETURN_ARRAYS in beam order, noise off) and d455_depth.npy, and the record
m4_folder('checks')/probe_run_N.json, which names them with their sha256 and holds the code hashes taken before the
run; one LOG.md line. The stage is never saved. The module imports at module level only the standard library, numpy,
paths, m4_paths, isaac_app and camera, and inside its functions depth_cam, labels, lidar_model, profiles and
scene_usd and the engine's modules.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import traceback

import numpy as np

import camera
import isaac_app
import m4_paths
import paths

CODE_FILES = ("camera.py", "depth_cam.py", "inset.py", "isaac_app.py", "jsnum.py", "labels.py", "lidar_model.py",
              "look.py", "m4_paths.py", "paths.py", "probe_lidar.py", "profiles.py", "scene_pkg.py", "scene_usd.py")
LIDARS = ("vlp16", "lms111", "os0_32")
MAX_FRAMES = 600
SWEEPS_WANTED = 4
SPEED_M_S = 1.0
STEP_M = 0.5
RING_M = 8.0
MOTION_DECISIONS = ("bvh", "per_return_pose", "frame_pose", "held_pose", "undecided")
FOLLOWS_DECISION = {"continuous": "per_return_pose", "stepped": "frame_pose", "held": "held_pose"}
MOTION_ARGS = ["--/renderer/raytracingMotion/enabled=true",
               "--/renderer/raytracingMotion/enableHydraEngineMasking=true",
               "--/renderer/raytracingMotion/enabledForHydraEngines=0,1,2,3"]


# --------------------------------------------------------------------------------------------- the stage and checks

def probe_stage() -> dict:
    """The probe's stage: the sensors at (0, 0, 1) looking along +x, and labelled boxes (centre, size, class): the
    floor, the wall whose face lies 4 m ahead, the column and a ring of four walls 0.2 m thick whose inner faces lie
    RING_M from the sensor in plan, from the floor to 3 m."""
    ring = []
    for name, axis, sign in (("ring_east", 0, 1.0), ("ring_west", 0, -1.0), ("ring_north", 1, 1.0),
                             ("ring_south", 1, -1.0)):
        centre, size = [0.0, 0.0, 1.5], [2 * RING_M + 0.4, 2 * RING_M + 0.4, 3.0]
        centre[axis], size[axis] = sign * (RING_M + 0.1), 0.2
        ring.append({"name": name, "path": "/World/Probe/" + name.title().replace("_", ""), "centre": centre,
                     "size": size, "class": "wall"})
    return {"sensor": [0.0, 0.0, 1.0], "wall_x": 4.0,
            "prims": [{"name": "floor", "path": "/World/Probe/Floor", "centre": [5.0, 0.0, -0.05],
                       "size": [40.0, 40.0, 0.1], "class": "ground"},
                      {"name": "wall", "path": "/World/Probe/Wall", "centre": [4.125, 0.0, 2.0],
                       "size": [0.25, 4.0, 4.0], "class": "wall"},
                      {"name": "column", "path": "/World/Probe/Column", "centre": [2.5, 0.5, 1.5],
                       "size": [0.4, 0.4, 3.0], "class": "column"}] + ring}


def prim(stage: dict, name: str) -> dict:
    return next(p for p in stage["prims"] if p["name"] == name)


def _box_local(stage: dict, name: str, margin: float):
    p = prim(stage, name)
    c = np.asarray(p["centre"], float) - np.asarray(stage["sensor"], float)
    h = np.asarray(p["size"], float) / 2
    return c - h + margin, c + h - margin


def _on_wall_face(sweep: dict, stage: dict, margin=0.05) -> np.ndarray:
    lo, hi = _box_local(stage, "wall", 0.0)
    x, y, z = (np.asarray(sweep[k], np.float64) for k in ("x", "y", "z"))
    return (np.asarray(sweep["hit"], bool) & (np.abs(x - stage["wall_x"]) < 0.25) & (y > lo[1] + margin)
            & (y < hi[1] - margin) & (z > lo[2] + margin) & (z < hi[2] - margin))


def _wall_returns(sweep: dict, stage: dict, margin=0.05) -> np.ndarray:
    """The hits on the wall's face wherever the sensor stands: by the returns' prim when they carry one, else by the
    face's extent in y and z with x within 2 m of the wall."""
    lo, hi = _box_local(stage, "wall", 0.0)
    y, z = (np.asarray(sweep[k], np.float64) for k in ("y", "z"))
    inside = (np.asarray(sweep["hit"], bool) & (y > lo[1] + margin) & (y < hi[1] - margin) & (z > lo[2] + margin)
              & (z < hi[2] - margin))
    if "prim" in sweep:
        return inside & (np.asarray(sweep["prim"]) == prim(stage, "wall")["path"])
    return inside & (np.abs(np.asarray(sweep["x"], np.float64) - stage["wall_x"]) < 2.0)


def _in_column(sweep: dict, stage: dict) -> np.ndarray:
    lo, hi = _box_local(stage, "column", -0.002)
    x, y, z = (np.asarray(sweep[k], np.float64) for k in ("x", "y", "z"))
    return np.asarray(sweep["hit"], bool) & (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1]) & (z > lo[2]) & (
        z < hi[2])


def check_counts(sweep: dict, channels: int, ticks: int) -> dict:
    """Check 1: one full sweep of channels x ticks returns, hits and misses together, with the per-return fields, each
    as long as the sweep (aux data that were not filled fail)."""
    n = len(sweep["x"])
    fields = all(k in sweep and len(np.asarray(sweep[k])) == n for k in ("channel", "tick", "time_offset_ns", "normal"))
    ch = len(np.unique(sweep["channel"])) if "channel" in sweep else 0
    tk = len(np.unique(sweep["tick"])) if "tick" in sweep else 0
    hit = np.asarray(sweep["hit"], bool)
    ok = n == channels * ticks and ch == channels and tk == ticks and fields
    return {"ok": bool(ok), "numbers": {"returns": int(n), "channels": int(ch), "ticks": int(tk),
                                        "hits": int(hit.sum()), "misses": int((~hit).sum()), "fields": bool(fields)}}


def check_ranges(sweep: dict, stage: dict, tol: float = 1e-3) -> dict:
    """Check 2: the wall returns' range errors along their beams."""
    m = _on_wall_face(sweep, stage)
    x, y, z = (np.asarray(sweep[k], np.float64)[m] for k in ("x", "y", "z"))
    r = np.sqrt(x * x + y * y + z * z)
    err = r * np.abs(x - stage["wall_x"]) / np.where(x > 0, x, np.nan)
    worst = float(np.nanmax(err)) if len(err) else math.inf
    return {"ok": bool(len(err) > 0 and worst <= tol), "numbers": {"wall_returns": int(m.sum()), "max_err_m": worst}}


def check_ids(sweep: dict, stage: dict, share: float = 0.999) -> dict:
    """Check 3: the share of the wall and column returns whose object id maps to their prim."""
    wall, col = _on_wall_face(sweep, stage), _in_column(sweep, stage)
    want = np.where(wall, prim(stage, "wall")["path"], np.where(col, prim(stage, "column")["path"], ""))
    sel = wall | col
    got = np.asarray(sweep["prim"])[sel]
    total = int(sel.sum())
    good = int(np.sum(got == want[sel]))
    value = good / total if total else 0.0
    return {"ok": bool(total > 0 and value >= share), "numbers": {"returns": total, "mapped": good, "share": value}}


def check_repeat(a: dict, b: dict) -> dict:
    """Check 4: two sweeps at one pose are the same bit for bit on every return valid in both (the bytes of x, y and z,
    so NaN matches NaN and -0 differs from 0), with the same raw object ids when either carries them and the same
    prims; the returns valid in one sweep only (probe run 11: 40 of 28800) are counted with their prims, not
    compared."""
    ha, hb = np.asarray(a["hit"], bool), np.asarray(b["hit"], bool)
    same = {}
    if ha.shape != hb.shape:
        return {"ok": False, "numbers": {"shapes": [list(ha.shape), list(hb.shape)]}}
    both = ha & hb
    for k in ("x", "y", "z"):
        u, v = np.asarray(a[k])[both], np.asarray(b[k])[both]
        same[k] = bool(u.dtype == v.dtype and u.tobytes() == v.tobytes())
    pa = np.column_stack([np.asarray(a[k], np.float64)[both] for k in ("x", "y", "z")])
    pb = np.column_stack([np.asarray(b[k], np.float64)[both] for k in ("x", "y", "z")])
    differ = ~np.all((pa == pb) | (np.isnan(pa) & np.isnan(pb)), axis=1)
    d = np.abs(pa - pb)[differ]
    same["returns_differing"] = int(differ.sum())
    same["max_abs_diff_m"] = float(np.nanmax(d)) if d.size and np.isfinite(d).any() else 0.0
    one = ha != hb
    same["returns_valid_in_one"] = int(one.sum())
    prims_one = np.where(ha, np.asarray(a["prim"]), np.asarray(b["prim"]))[one]
    names, counts = np.unique(prims_one.astype(str), return_counts=True)
    same["valid_in_one_prims"] = {str(n): int(c) for n, c in zip(names, counts)}
    pts = np.where(ha[:, None], np.column_stack([np.asarray(a[k], np.float64) for k in ("x", "y", "z")]),
                   np.column_stack([np.asarray(b[k], np.float64) for k in ("x", "y", "z")]))[one]
    r = np.linalg.norm(pts, axis=1) if len(pts) else np.zeros(0)
    same["valid_in_one_range_m"] = [float(r.min()), float(r.max())] if len(r) else None
    same["prim"] = bool(np.array_equal(np.asarray(a["prim"]), np.asarray(b["prim"])))
    keys = ["x", "y", "z", "prim"]
    if "obj_id" in a or "obj_id" in b:
        same["obj_id"] = bool("obj_id" in a and "obj_id" in b
                              and np.array_equal(np.asarray(a["obj_id"]), np.asarray(b["obj_id"])))
        keys.append("obj_id")
    return {"ok": all(same[k] for k in keys), "numbers": same}


def check_motion(sweep: dict, stage: dict, speed: float, tol: float = 5e-3) -> dict:
    """Check 6: the wall returns of a sensor moving at speed along +x lie at wall_x - (x0 + speed t) for their time
    offsets t, with x0 (the sensor's travel at the sweep's start) fitted as the median."""
    m = _wall_returns(sweep, stage)
    x = np.asarray(sweep["x"], np.float64)[m]
    t = np.asarray(sweep["time_offset_ns"], np.float64)[m] / 1e9
    if not len(x):
        return {"ok": False, "numbers": {"wall_returns": 0}}
    x0 = float(np.median(stage["wall_x"] - speed * t - x))
    res = np.abs(x - (stage["wall_x"] - x0 - speed * t))
    return {"ok": bool(res.max() <= tol), "numbers": {"wall_returns": int(m.sum()), "x0_m": x0,
                                                     "max_residual_m": float(res.max())}}


X_PLANES = (("wall", -1.0), ("ring_east", -1.0), ("ring_west", 1.0))      # faces normal to x, seen from the sensor


def _plane_returns(sweep: dict, stage: dict, margin: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """The sensor's x that each return on a face normal to x implies (the face's x minus the return's x) and the
    returns' times in s: the wall's face and the ring's east and west inner faces, each return chosen by its prim
    (by the wall's extent when the sweep carries no prims) and kept margin inside its face in y and z."""
    xs, ts = [], []
    s0 = np.asarray(stage["sensor"], float)
    for name, side in X_PLANES:
        p = prim(stage, name)
        c, h = np.asarray(p["centre"], float) - s0, np.asarray(p["size"], float) / 2
        face = c[0] + side * h[0]
        y, z = (np.asarray(sweep[k], np.float64) for k in ("y", "z"))
        m = (np.asarray(sweep["hit"], bool) & (y > c[1] - h[1] + margin) & (y < c[1] + h[1] - margin)
             & (z > c[2] - h[2] + margin) & (z < c[2] + h[2] - margin))
        if "prim" in sweep:
            m &= np.asarray(sweep["prim"]) == p["path"]
        elif name != "wall":
            continue
        else:
            m &= np.abs(np.asarray(sweep["x"], np.float64) - stage["wall_x"]) < 2.0
        xs.append(face - np.asarray(sweep["x"], np.float64)[m])
        ts.append(np.asarray(sweep["time_offset_ns"], np.float64)[m] / 1e9)
    return np.concatenate(xs), np.concatenate(ts)


def motion_statement(sweep: dict, stage: dict, speed: float, tol: float = 5e-3) -> dict:
    """The pose a moving sensor's returns were cast from (check 6's statement): the sensor's x that each return on a
    face normal to x implies (_plane_returns: the wall and the ring's east and west faces, which spread over the whole
    sweep) against the return's time. 'held' when every implied x lies within tol of their median (one
    pose for the sweep), else 'continuous' when a straight line fits them within tol (each return from its own time's
    pose), else 'stepped' when 2 to 12 levels 1 mm apart remain (a pose per frame), else 'other'."""
    xs, t = _plane_returns(sweep, stage)
    if not len(xs):
        return {"plane_returns": 0, "follows": "other"}
    held = float(np.abs(xs - np.median(xs)).max())
    slope, x0 = (float(v) for v in np.polyfit(t, xs, 1)) if np.ptp(t) > 0 else (0.0, float(np.median(xs)))
    lin = float(np.abs(xs - (x0 + slope * t)).max())
    levels = int(len(np.unique(np.rint(xs * 1000.0))))
    follows = ("held" if held <= tol else "continuous" if lin <= tol else "stepped" if 2 <= levels <= 12
               else "other")
    return {"plane_returns": int(len(xs)), "slope_m_s": slope, "x0_m": x0, "held_residual_max_m": held,
            "linear_residual_max_m": lin, "levels_1mm": levels, "speed_m_s": float(speed),
            "timestamp_ns": int(sweep.get("timestamp_ns", -1)), "follows": follows}


def check_step(held: list, stage: dict, travel: float, tol: float = 1e-3) -> dict:
    """Check 9: after a pose step to travel (the sensor's x relative to the stage's sensor), the share of each held
    sweep's returns on the faces normal to x cast from the new pose (implied x within tol of travel); ok when the last
    held sweep has every such return from the new pose, and settled_frame_needed says whether the first one still held
    older returns."""
    rows = []
    for s in held:
        xs, _ = _plane_returns(s, stage)
        share = float(np.mean(np.abs(xs - travel) <= tol)) if len(xs) else 0.0
        rows.append({"timestamp_ns": int(s.get("timestamp_ns", -1)), "plane_returns": int(len(xs)),
                     "share_new_pose": share})
    return {"ok": bool(rows) and rows[-1]["share_new_pose"] == 1.0,
            "numbers": {"travel_m": float(travel), "sweeps": rows,
                        "settled_frame_needed": bool(rows) and rows[0]["share_new_pose"] < 1.0}}


def synthetic_d455(stage: dict, k: dict) -> tuple[np.ndarray, np.ndarray]:
    """The depth and class codes that a perfect D455 at the sensor sees of the wall alone (tests)."""
    import labels
    h, w = int(k["height"]), int(k["width"])
    u = np.arange(w) + 0.5
    v = np.arange(h) + 0.5
    lo, hi = _box_local(stage, "wall", 0.0)
    ys = -(u - k["cx"]) / k["fx"] * stage["wall_x"]
    zs = -(v - k["cy"]) / k["fy"] * stage["wall_x"]
    inside = (zs[:, None] > lo[2]) & (zs[:, None] < hi[2]) & (ys[None, :] > lo[1]) & (ys[None, :] < hi[1])
    depth = np.where(inside, stage["wall_x"], np.inf).astype(np.float32)
    sem = np.where(inside, labels.CODE["wall"], labels.SKY).astype(np.int32)
    return depth, sem


def tick_to_column(ticks, step: float, h_fov: float, rotation: str = "ccw") -> np.ndarray:
    """beam_table's column of RTX ticks under lidar_model's rotor settings (offset 180): for a counter-clockwise
    LiDAR the tick itself for a full turn and the tick minus the sector's first valid tick for a sector; for a
    clockwise full turn (-tick) mod n, as lidar_model.column_of_tick gives it (tick k fires at 180 - k step);
    ValueError for a clockwise sector."""
    ticks = np.asarray(ticks, np.int64)
    n = int(round(360 / step))
    if rotation == "cw":
        if h_fov < 360:
            raise ValueError("a clockwise sector is not supported (no probe run has shown RTX's valid window under CW)")
        return (-ticks) % n
    if rotation != "ccw":
        raise ValueError(f"rotation {rotation!r} is not 'ccw' or 'cw'")
    if h_fov >= 360:
        return ticks % n
    first = int(math.ceil((180.0 - h_fov / 2 - 1e-4) / step))
    return ticks - first


def tick_from_time(time_offset_ns, channel, fire_ns, rate_hz: float, ticks_per_turn: int) -> np.ndarray:
    """The rotor tick of each return from its time offset: round((t - the emitter's fire time) rate ticks), since the
    rotor turns evenly and the sweep's time 0 is the rotation's tick 0 (for a sector too, whose first valid tick comes
    later, as in the SICK TiM781 tutorial). Run 4 found that RTX labels the first frame's returns of the first emitter
    with other ticks (the VLP-16's 1500 more, mod 1800) while their times and points are right, so the tick comes from
    the time, and tick_to_column turns it into beam_table's column."""
    t = np.asarray(time_offset_ns, np.float64)
    fire = np.asarray(fire_ns, np.float64)[np.asarray(channel, np.int64)]
    return np.rint((t - fire) * 1e-9 * float(rate_hz) * int(ticks_per_turn)).astype(np.int64)


def lidar_fire_times(prof: dict) -> list:
    """The emitters' fire times in ns within a tick, as lidar_model.omni_attributes sets them."""
    import lidar_model
    return list(lidar_model.omni_attributes(prof)[lidar_model.CORE + "emitterState:s001:fireTimeNs"])


def add_columns(sweep: dict, prof: dict) -> dict:
    """The sweep with 'column' from its returns' times (tick_from_time, then tick_to_column; the line-62 ruling) and
    'tick_column' from RTX's tick labels, kept for the record. A sector LiDAR, authored as a full turn
    (lidar_model.omni_attributes), keeps only the returns whose column lies in its sector."""
    import lidar_model
    h_res, h_fov = float(prof["h_res_deg"]), float(prof["h_fov_deg"])
    ticks = tick_from_time(sweep["time_offset_ns"], sweep["channel"], lidar_fire_times(prof), float(prof["rate_hz"]),
                           int(round(360 / h_res)))
    rot = prof["rotation"]
    out = dict(sweep, column=tick_to_column(ticks, h_res, h_fov, rot),
               tick_column=tick_to_column(sweep["tick"], h_res, h_fov, rot))
    if h_fov >= 360:
        return out
    keep = (out["column"] >= 0) & (out["column"] < len(lidar_model.beam_table(prof)["azimuths_deg"]))
    n = len(keep)
    return {k: (np.asarray(v)[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v)
            for k, v in out.items()}


def place_beams(sweep: dict, table: dict, tol_deg: float = 0.01) -> dict:
    """Each return's beam of the table: by its time's column (the sweep's 'column'), the returns with a time first and
    then those with time 0, each beam once; a hit left over by its direction (the table's nearest column and its
    channel's elevation, both within tol_deg); the misses left over by elimination, onto the beams still free in beam
    order, when they are as many. The sweep with its final channel and column and 'placement': {by_time,
    by_direction, by_elimination, unplaced, time_zero, duplicates}."""
    el_t = np.asarray(table["elevations_deg"], np.float64)
    az_t = np.asarray(table["azimuths_deg"], np.float64)
    nch, ncol = len(el_t), len(az_t)
    n = len(sweep["x"])
    ch = np.asarray(sweep["channel"], np.int64).copy()
    col = np.asarray(sweep["column"], np.int64).copy()
    hit = np.asarray(sweep["hit"], bool)
    zero = np.asarray(sweep["time_offset_ns"], np.int64) == 0
    inside = (ch >= 0) & (ch < nch) & (col >= 0) & (col < ncol)
    taken = np.zeros(nch * ncol, bool)
    placed = np.zeros(n, bool)
    duplicates = 0
    for group in (~zero, zero):
        for i in np.nonzero(group & inside)[0]:
            k = int(ch[i] * ncol + col[i])
            if taken[k]:
                duplicates += 1
            else:
                taken[k] = placed[i] = True
    by_time = int(placed.sum())
    by_direction = 0
    left = np.nonzero(hit & ~placed)[0]
    if len(left):
        x, y, z = (np.asarray(sweep[k], np.float64)[left] for k in ("x", "y", "z"))
        az = np.degrees(np.arctan2(y, x))
        el = np.degrees(np.arctan2(z, np.hypot(x, y)))
        step = float(az_t[1] - az_t[0]) if ncol > 1 else 1.0
        full = ncol > 1 and abs(ncol * step - 360.0) < 1e-6
        near = np.rint((az - az_t[0]) / step).astype(np.int64)
        near = near % ncol if full else near
        for j, i in enumerate(left):
            c = int(near[j])
            h = int(ch[i]) if 0 <= ch[i] < nch else int(np.argmin(np.abs(el_t - el[j])))
            if not 0 <= c < ncol:
                continue
            if abs((az[j] - az_t[c] + 180.0) % 360.0 - 180.0) > tol_deg or abs(el[j] - el_t[h]) > tol_deg:
                continue
            if not taken[h * ncol + c]:
                taken[h * ncol + c] = placed[i] = True
                ch[i], col[i] = h, c
                by_direction += 1
    rest = np.nonzero(~placed)[0]
    free = np.nonzero(~taken)[0]
    by_elimination = 0
    if len(rest) and len(rest) == len(free) and not hit[rest].any():
        ch[rest], col[rest] = free // ncol, free % ncol
        placed[rest] = True
        by_elimination = int(len(rest))
    return dict(sweep, channel=ch, column=col,
                placement={"by_time": by_time, "by_direction": by_direction, "by_elimination": by_elimination,
                           "unplaced": int((~placed).sum()), "time_zero": int(zero.sum()), "duplicates": duplicates})


def check_beams(sweep: dict, table: dict, tol_deg: float = 0.01) -> dict:
    """Check 10 (added to the plan's nine): the sweep's returns, hits and misses, map one to one onto the beams of the
    table (every return's channel and column inside it, no beam twice, none without a return), and every hit lies at
    its channel's elevation and its column's azimuth within tol_deg."""
    el_t = np.asarray(table["elevations_deg"], np.float64)
    az_t = np.asarray(table["azimuths_deg"], np.float64)
    nch, ncol = len(el_t), len(az_t)
    ch = np.asarray(sweep["channel"], np.int64)
    col = np.asarray(sweep["column"] if "column" in sweep else sweep["tick"], np.int64)
    hit = np.asarray(sweep["hit"], bool)
    inside = (col >= 0) & (col < ncol) & (ch >= 0) & (ch < nch)
    distinct = int(len(np.unique(ch[inside] * ncol + col[inside])))
    duplicates = int(inside.sum()) - distinct
    without = nch * ncol - distinct
    h = hit & inside
    x, y, z = (np.asarray(sweep[k], np.float64)[h] for k in ("x", "y", "z"))
    d_az = (np.degrees(np.arctan2(y, x)) - az_t[col[h]] + 180.0) % 360.0 - 180.0
    d_el = np.degrees(np.arctan2(z, np.hypot(x, y))) - el_t[ch[h]]
    n = len(sweep["x"])
    mx_az = float(np.abs(d_az).max()) if len(d_az) else math.inf
    mx_el = float(np.abs(d_el).max()) if len(d_el) else math.inf
    ok = (n == nch * ncol and bool(inside.all()) and duplicates == 0 and without == 0 and mx_az <= tol_deg
          and mx_el <= tol_deg)
    tick_off = (int(np.sum(np.asarray(sweep["tick_column"]) != np.asarray(sweep["column"])))
                if "tick_column" in sweep and "column" in sweep else None)
    return {"ok": bool(ok), "numbers": {"returns": int(n), "beams": int(nch * ncol),
                                        "returns_outside_table": int((~inside).sum()),
                                        "hits_outside_table": int((hit & ~inside).sum()),
                                        "duplicate_beams": duplicates, "beams_without_return": int(without),
                                        "max_az_err_deg": mx_az, "max_el_err_deg": mx_el,
                                        "hits_off_by_azimuth": int(np.sum(np.abs(d_az) > tol_deg)),
                                        "tick_labels_off": tick_off, "placement": sweep.get("placement")}}


def check_d455(depth, sem, k: dict, stage: dict) -> dict:
    """Check 7: the depth at the wall's centre, the wall's edges on the centre row and the class there."""
    import labels
    depth = np.asarray(depth, np.float64)
    cy, cx = int(k["cy"]), int(k["cx"])
    centre = float(depth[cy, cx])
    lo, hi = _box_local(stage, "wall", 0.0)
    want = [k["cx"] - k["fx"] * hi[1] / stage["wall_x"], k["cx"] - k["fx"] * lo[1] / stage["wall_x"]]
    row = np.abs(depth[cy] - stage["wall_x"]) <= 0.01
    cols = np.nonzero(row)[0]
    edges = [float(cols[0]), float(cols[-1] + 1)] if len(cols) else [math.nan, math.nan]
    edge_err = max(abs(edges[0] - want[0]), abs(edges[1] - want[1])) if len(cols) else math.inf
    cls = int(np.asarray(sem)[cy, cx])
    ok = abs(centre - stage["wall_x"]) <= 1e-3 and edge_err <= 1.0 and cls == labels.CODE["wall"]
    return {"ok": bool(ok), "numbers": {"centre_m": centre, "edges_px": edges, "expected_edges_px": want,
                                        "edge_err_px": float(edge_err), "centre_class": cls}}


def _label(depth, new, old) -> str:
    d = np.asarray(depth, np.float64)
    if np.allclose(d, new, atol=1e-3, equal_nan=True):
        return "kept"
    if np.allclose(d, old, atol=1e-3, equal_nan=True):
        return "previous"
    return "other"


def check_first_capture(first, settle, new, old) -> dict:
    """Check 8: what the first capture after a camera move shows, and the settle capture's pose."""
    a, b = _label(first, new, old), _label(settle, new, old)
    return {"ok": b == "kept", "numbers": {"first": a, "settle": b}}


def make_record(run: int, settings: dict, checks: dict, decisions: dict, files: dict, code: dict,
                versions: dict | None = None) -> dict:
    """The probe record: code holds the hashes taken before the run, and settings' code_changed the code files whose
    hash differs now (empty when none changed while it ran); versions adds the engine's to python's and numpy's."""
    now = paths.code_hashes(*CODE_FILES)
    changed = sorted(name for name in CODE_FILES if now.get(name) != code.get(name))
    return {"run": int(run), "settings": dict(settings, code_changed=changed), "checks": checks,
            "decisions": decisions, "files": files, "code": dict(code),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, **(versions or {})}}


# ------------------------------------------------------------------------------------------------------- Isaac Sim

def _box_triangles(centre, size) -> tuple[np.ndarray, np.ndarray]:
    c, h = np.asarray(centre, float), np.asarray(size, float) / 2
    points, normals = [], []
    for axis in range(3):
        u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
        for sign in (-1.0, 1.0):
            n = sign * np.eye(3)[axis]
            quad = [c + h * (n + a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            if np.dot(np.cross(quad[1] - quad[0], quad[2] - quad[0]), n) < 0:
                quad.reverse()
            for i in (0, 1, 2, 0, 2, 3):
                points.append(quad[i])
                normals.append(n)
    return np.array(points), np.array(normals)


def _gmo_arrays(gmo, id_map: dict, parse_object_ids) -> dict:
    """A captured sweep's arrays, each a copy: the engine reuses its output buffer from frame to frame (probe run 9's
    five moving sweeps, stored as views, all showed the last sweep's points)."""
    n = int(gmo.numElements)
    x = np.array(gmo.x, np.float32, copy=True)[:n].copy()
    y = np.array(gmo.y, np.float32, copy=True)[:n].copy()
    z = np.array(gmo.z, np.float32, copy=True)[:n].copy()
    out = {"x": x, "y": y, "z": z, "hit": np.isfinite(x) & ((x != 0) | (y != 0) | (z != 0))}
    for key, name in (("channel", "channelId"), ("tick", "tickId"), ("time_offset_ns", "timeOffsetNs"),
                      ("echo", "echoId"), ("flags", "flags"), ("emitter", "emitterId")):
        if hasattr(gmo, name):
            out[key] = np.array(getattr(gmo, name), copy=True)[:n].astype(np.int64)
    if hasattr(gmo, "hitNormals"):
        out["normal"] = np.array(gmo.hitNormals, np.float32, copy=True).reshape(-1, 3)[:n].copy()
    ids = parse_object_ids(gmo.objId) if hasattr(gmo, "objId") else [0] * n
    low = (1 << 96) - 1
    out["prim"] = np.array([id_map.get(i, id_map.get(i & low, "")) for i in ids][:n])
    out["obj_id"] = np.array([str(i) for i in ids][:n])
    out["scan"] = {k: int(getattr(gmo, k)) for k in ("scanIdx", "scanComplete", "frameId", "cycleCnt")
                   if hasattr(gmo, k) and np.ndim(getattr(gmo, k)) == 0}
    out["timestamp_ns"] = int(gmo.timestampNs)
    return out


def _return_arrays(sweep: dict, stage: dict) -> dict:
    """lidar_model.RETURN_ARRAYS of a placed sweep in beam order (channel, then column, ascending): misses with NaN
    points and ranges, element -1 and the sky's class; ValueError when the returns do not map one to one onto the
    beams (a beam twice or a column below 0)."""
    import labels
    ch = np.asarray(sweep["channel"], np.int64)
    col = np.asarray(sweep["column"], np.int64)
    order = np.lexsort((col, ch))
    ch_o, col_o = ch[order], col[order]
    if len(order) and (ch_o.min() < 0 or col_o.min() < 0
                       or np.any((np.diff(ch_o) == 0) & (np.diff(col_o) == 0))):
        raise ValueError("the returns do not map one to one onto the beams")
    s = {k: (np.asarray(v)[order] if isinstance(v, np.ndarray) and len(v) == len(order) else v)
         for k, v in sweep.items()}
    pts = np.column_stack([s["x"], s["y"], s["z"]]).astype(np.float32)
    hit = np.asarray(s["hit"], bool)
    pts[~hit] = np.nan
    r = np.linalg.norm(pts.astype(np.float64), axis=1)
    normal = np.asarray(s.get("normal", np.zeros((len(r), 3))), np.float64)
    cosi = np.abs(np.sum(normal * pts.astype(np.float64), axis=1)) / np.where(r > 0, r, np.nan)
    names = {p["path"]: (k, p["class"]) for k, p in enumerate(stage["prims"])}
    element = np.array([names.get(str(p), (-1, None))[0] for p in s["prim"]], np.int64)
    cls = np.array([labels.CODE[names[str(p)][1]] if str(p) in names else labels.SKY for p in s["prim"]], np.int32)
    return {"points": pts, "ranges": np.where(hit, r, np.nan), "channel": ch_o.astype(np.int32),
            "column": col_o.astype(np.int32), "time_offset_s": np.asarray(s["time_offset_ns"], np.float64) / 1e9,
            "cos_incidence": cosi, "element": np.where(hit, element, -1),
            "cls": np.where(hit, cls, labels.SKY).astype(np.int32), "hit": hit}


def _placed(arr: dict, prof: dict, table: dict) -> dict:
    """A captured sweep with its columns and beams (add_columns, place_beams) when it carries ticks, times and
    channels."""
    if not all(k in arr for k in ("tick", "time_offset_ns", "channel")):
        return arr
    return place_beams(add_columns(arr, prof), table)


def _engine_versions() -> dict:
    """USD's version and the installed isaacsim's version from its package metadata, each an error text when it cannot
    be read (no file is opened: render_frames.isaac_release's read of the VERSION file is the guards' one named
    exception)."""
    import importlib.metadata
    out = {}
    try:
        from pxr import Usd
        out["usd"] = ".".join(str(v) for v in Usd.GetVersion())
    except Exception as e:
        out["usd"] = f"{type(e).__name__}: {e}"
    try:
        out["isaacsim"] = importlib.metadata.version("isaacsim")
    except Exception as e:
        out["isaacsim"] = f"{type(e).__name__}: {e}"
    return out


MOTION_WORDS = {
    "bvh": "under Motion BVH each return of a moving sensor was cast from the sensor's pose at its own time",
    "per_return_pose": "without Motion BVH each return of a moving sensor was cast from the sensor's pose at its own "
                       "time, so a return is placed from that pose",
    "frame_pose": "without Motion BVH each return of a moving sensor was cast from the sensor's pose in its render "
                  "frame, so a return is placed from its frame's pose",
    "held_pose": "without Motion BVH every return of a sweep was cast from one pose, so a sweep is placed from that "
                 "pose",
    "undecided": "the moving sweeps decided no placement"}


def _listed(numbers: list) -> str:
    ns = [str(n) for n in sorted(numbers)]
    return ns[0] if len(ns) == 1 else ", ".join(ns[:-1]) + " and " + ns[-1]


def _set_arrays(prim, arrays: dict, Sdf, Vt) -> None:
    """The array attributes of the LiDAR's schema, set on its prim after Lidar() created it: Replicator's creation
    unpacks a list into the array type's constructor, so the probe sets uint[] (fireTimeNs, channelId) and float[]
    (the rest) itself."""
    for key, values in arrays.items():
        uint = key.endswith(("fireTimeNs", "channelId"))
        typed = Vt.UIntArray([int(v) for v in values]) if uint else Vt.FloatArray([float(v) for v in values])
        attr = prim.GetAttribute(key)
        if not attr:
            attr = prim.CreateAttribute(key, Sdf.ValueTypeNames.UIntArray if uint else Sdf.ValueTypeNames.FloatArray,
                                        False)
        if not attr.Set(typed):
            raise RuntimeError(f"{prim.GetPath()}: {key} could not be set")


def run_probe(app, run: int, motion_bvh: bool, out_dir: str, step_hz: float = 60.0) -> dict:
    """The probe inside Isaac Sim: builds the stage, captures and judges (module docstring)."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    import omni.timeline
    from isaacsim.sensors.experimental.rtx import (Lidar, LidarSensor, parse_generic_model_output_data,
                                                   parse_object_ids, parse_stable_id_map_data)
    from pxr import Gf, Sdf, UsdGeom, UsdLux, Vt
    import depth_cam
    import lidar_model
    import profiles
    import scene_usd

    st = probe_stage()
    checks, numbers = {}, {}
    stage = stage_utils.create_new_stage()
    stage.SetTimeCodesPerSecond(float(step_hz))          # the render step 1 / step_hz (run 11: the timeline alone
    stage.SetFramesPerSecond(float(step_hz))             # kept 60)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    app.update()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Probe")
    UsdGeom.Scope.Define(stage, scene_usd.LOOKS_PATH)
    material = scene_usd._preview_surface(stage, *scene_usd.CONCRETE)
    for p in st["prims"]:
        scene_usd._triangle_mesh(stage, p["path"], *_box_triangles(p["centre"], p["size"]), material, p["class"])
    UsdLux.DistantLight.Define(stage, "/World/Light").CreateIntensityAttr(3000.0)
    app.update()
    sensors = {}
    for name in LIDARS:
        prof = lidar_model.load(name)
        try:
            attrs = lidar_model.omni_attributes(prof)
            scalars = {key: v for key, v in attrs.items() if not isinstance(v, list)}
            lid = Lidar(f"/World/Probe/Lidar_{name}", attributes=scalars, aux_output_level="FULL",
                        positions=[st["sensor"]])
            _set_arrays(lid.prims[0], {key: v for key, v in attrs.items() if isinstance(v, list)}, Sdf, Vt)
            sensors[name] = (lid, LidarSensor(lid, annotators=["generic-model-output", "stable-id-map"]), prof)
        except Exception as e:                                       # a schema refusal is a finding
            numbers[f"author_{name}"] = f"{type(e).__name__}: {e}"
            isaac_app.say(f"AUTHOR {name} FAILED: {type(e).__name__}: {e}")
    tables = {n: lidar_model.beam_table(sensors[n][2]) for n in sensors}
    versions = _engine_versions()
    try:
        import carb
        numbers["raytracing_motion_enabled"] = carb.settings.get_settings().get("/renderer/raytracingMotion/enabled")
    except Exception as e:
        numbers["raytracing_motion_enabled"] = f"{type(e).__name__}: {e}"
    k = depth_cam.intrinsics(profiles.SENSORS["d455"])
    main_cam = isaac_app.make_camera(stage, "/World/Probe/Cam")
    pose0 = {"x": st["sensor"][0], "y": st["sensor"][1], "z": st["sensor"][2], "yaw_deg": 0.0, "pitch_deg": 0.0,
             "roll_deg": 0.0}
    isaac_app.set_camera_pose(main_cam.GetPrim(), pose0)
    d455 = UsdGeom.Camera.Define(stage, "/World/Probe/D455")
    for nm, value in camera.usd_lens(k).items():
        d455.GetPrim().GetAttribute(nm).Set(Gf.Vec2f(*value) if nm == "clippingRange" else value)
    isaac_app.set_camera_pose(d455.GetPrim(), pose0)
    _, main_ann = isaac_app.attach_annotators("/World/Probe/Cam", (1920, 1080))
    _, d_ann = isaac_app.attach_annotators("/World/Probe/D455", (int(k["width"]), int(k["height"])))
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_end_time(1e6)
    for setter in ("set_time_codes_per_second", "set_target_framerate"):     # the render step: 1 / step_hz
        try:
            getattr(timeline, setter)(float(step_hz))
        except Exception as e:
            numbers[setter] = f"{type(e).__name__}: {e}"
    numbers["time_codes_per_second"] = float(timeline.get_time_codes_per_second())
    timeline.play()
    frame_times = []
    sweeps = {name: [] for name in sensors}
    seen_ts = {name: set() for name in sensors}
    id_maps = {name: {} for name in sensors}
    frames_of = {name: [] for name in sensors}
    for frame in range(MAX_FRAMES):
        app.update()
        if frame < 8:
            frame_times.append(float(timeline.get_current_time()))
        for name, (lid, sensor, prof) in sensors.items():
            if not id_maps[name]:
                raw, _ = sensor.get_data("stable-id-map")
                if raw is not None:
                    try:
                        id_maps[name] = parse_stable_id_map_data(raw.numpy() if hasattr(raw, "numpy") else raw)
                    except Exception as e:
                        numbers[f"id_map_{name}"] = f"{type(e).__name__}: {e}"
            data, _ = sensor.get_data("generic-model-output")
            if data is None:
                continue
            gmo = parse_generic_model_output_data(data)
            if int(gmo.numElements) <= 0 or int(gmo.timestampNs) in seen_ts[name]:
                continue
            seen_ts[name].add(int(gmo.timestampNs))
            if "gmo_fields" not in numbers:
                numbers["gmo_fields"] = sorted(a for a in dir(gmo) if not a.startswith("_"))
            sweeps[name].append(_placed(_gmo_arrays(gmo, id_maps[name], parse_object_ids), prof, tables[name]))
            frames_of[name].append(frame)
        if sensors and all(len(v) >= SWEEPS_WANTED for v in sweeps.values()):
            break
    numbers["frames_run"] = frame + 1
    numbers["step_hz"] = float(step_hz)
    numbers["first_frame_times"] = frame_times
    numbers["sweeps"] = {n: len(v) for n, v in sweeps.items()}
    numbers["sweep_frames"] = frames_of
    numbers["elements"] = {n: [len(s["x"]) for s in v] for n, v in sweeps.items()}
    numbers["id_map_sizes"] = {n: len(m) for n, m in id_maps.items()}
    files = {}

    def last(name, i=-1):
        return sweeps[name][i] if sweeps.get(name) else None

    def guard(name, fn):
        try:
            checks[name] = fn()
        except Exception as e:
            checks[name] = {"ok": False, "numbers": {"error": f"{type(e).__name__}: {e}"}}
            traceback.print_exc()

    guard("check_1", lambda: check_counts(last("vlp16"), len(tables["vlp16"]["elevations_deg"]),
                                          len(tables["vlp16"]["azimuths_deg"])))
    guard("check_2", lambda: {"ok": len(sensors) == len(LIDARS) and all(check_ranges(last(n), st)["ok"]
                                                                         for n in sensors),
                              "numbers": {n: check_ranges(last(n), st)["numbers"] for n in sensors}})
    guard("check_3", lambda: check_ids(last("vlp16"), st))
    guard("check_4", lambda: check_repeat(last("vlp16", -2), last("vlp16", -1)))
    def beams_of(s, table):
        b = check_beams(s, table)["numbers"]
        return {"ok": check_beams(s, table)["ok"], "timestamp_ns": int(s.get("timestamp_ns", -1)),
                "scan": s.get("scan"),
                **{k: b[k] for k in ("returns", "returns_outside_table", "duplicate_beams", "beams_without_return",
                                     "placement")}}

    guard("check_5", lambda: {"ok": True, "numbers": {
        "frames_between_sweeps": {n: list(np.diff(f).tolist()) for n, f in frames_of.items()},
        "complete": {n: [check_beams(s, tables[n])["ok"] for s in sweeps[n]] for n in sensors},
        "sweeps": {n: [beams_of(s, tables[n]) for s in sweeps[n]] for n in sensors}}})
    guard("check_10", lambda: {"ok": len(sensors) == len(LIDARS) and all(
        check_beams(last(n), tables[n])["ok"] for n in sensors),
        "numbers": {n: check_beams(last(n), tables[n])["numbers"] for n in sensors}})
    numbers["flags"] = {}
    for n in sensors:
        s = last(n)
        if s is not None and "flags" in s:
            hit, f = np.asarray(s["hit"], bool), np.asarray(s["flags"])
            numbers["flags"][n] = {"hits": [int(v) for v in np.unique(f[hit])],
                                   "misses": [int(v) for v in np.unique(f[~hit])],
                                   "misses_with_prim": int(np.sum(~hit & (np.asarray(s["prim"]) != "")))}
    for n in sensors:
        if sweeps[n]:
            try:
                data = paths.npz_bytes(**_return_arrays(last(n), st))
            except ValueError as e:                                   # not one to one: no RETURN_ARRAYS file
                numbers[f"file_{n}"] = str(e)
                continue
            path = os.path.join(out_dir, f"lidar_{n}.npz")
            paths.write_new(path, data)
            files[os.path.basename(path)] = paths.sha256(data)
    import omni.replicator.core as rep  # noqa: F401  (capture's orchestrator)
    cap = isaac_app.capture(d_ann)
    isaac_app.capture(main_ann)
    sem_ids, id_to_labels = cap["sem"]
    import labels
    codes = np.full(sem_ids.shape, labels.SKY, np.int32)
    for key, value in (id_to_labels or {}).items():
        name = value.get("class") if isinstance(value, dict) else None
        if name in labels.CODE:
            codes[sem_ids == int(key)] = labels.CODE[name]
    depth = np.asarray(cap["depth"], np.float32)
    guard("check_7", lambda: check_d455(depth, codes, k, st))
    data = paths.npy_bytes(depth)
    paths.write_new(os.path.join(out_dir, "d455_depth.npy"), data)
    files["d455_depth.npy"] = paths.sha256(data)
    moved = dict(pose0, x=pose0["x"] + 1.0)
    isaac_app.set_camera_pose(d455.GetPrim(), moved)
    first = np.asarray(isaac_app.capture(d_ann)["depth"], np.float64)
    settle = np.asarray(isaac_app.capture(d_ann)["depth"], np.float64)
    old = depth.astype(np.float64)
    new_c = old.copy()
    new_c[np.isfinite(new_c)] -= 1.0                          # every finite depth on the wall 1 m nearer
    guard("check_8", lambda: check_first_capture(first[int(k["cy"]), int(k["cx"])], settle[int(k["cy"]), int(k["cx"])],
                                                 new_c[int(k["cy"]), int(k["cx"])], old[int(k["cy"]), int(k["cx"])]))
    decisions = {"motion": "undecided", "ids": "gmo"}
    if "vlp16" in sensors:
        # the pose is written at default time once per frame, as in run 3, which gave sweeps without a crash; run 5's
        # time samples stopped the sweeps and clearing them lost the GPU
        lprim = stage.GetPrimAtPath("/World/Probe/Lidar_vlp16")
        xf = UsdGeom.Xformable(lprim)
        ops = [o for o in xf.GetOrderedXformOps() if o.GetOpType() == UsdGeom.XformOp.TypeTranslate]
        op = ops[0] if ops else xf.AddTranslateOp()
        base = Gf.Vec3d(*st["sensor"])
        timeline.play()                       # the captures above pause the timeline (run 8 captured no moving sweep)
        app.update()
        numbers["motion_timeline_playing"] = bool(timeline.is_playing())
        t0 = timeline.get_current_time()
        dt = 1.0 / float(step_hz)
        numbers["motion"] = {"translate_ops": len(ops), "t0": t0, "frames": []}
        moving = []
        for frame in range(MAX_FRAMES):
            now = timeline.get_current_time()
            op.Set(Gf.Vec3d(base[0] + SPEED_M_S * (now + dt - t0), base[1], base[2]))
            app.update()
            data, _ = sensors["vlp16"][1].get_data("generic-model-output")
            got = None
            if data is not None:
                gmo = parse_generic_model_output_data(data)
                if int(gmo.numElements) > 0 and int(gmo.timestampNs) not in seen_ts["vlp16"]:
                    seen_ts["vlp16"].add(int(gmo.timestampNs))
                    moving.append(_placed(_gmo_arrays(gmo, id_maps["vlp16"], parse_object_ids), sensors["vlp16"][2],
                                          tables["vlp16"]))
                    got = int(gmo.numElements)
            if frame < 40:
                numbers["motion"]["frames"].append([round(now - t0, 5), round(base[0] + SPEED_M_S * (now + dt - t0),
                                                                                5), got])
            if len(moving) >= 5:
                break
        numbers["motion"]["sweeps"] = len(moving)
        for i, s in enumerate(moving):
            try:
                data = paths.npz_bytes(**_return_arrays(s, st))
            except ValueError as e:
                numbers["motion"][f"file_{i}"] = str(e)
                continue
            name = f"lidar_vlp16_moving_{i}.npz"
            paths.write_new(os.path.join(out_dir, name), data)
            files[name] = paths.sha256(data)
        statements = [motion_statement(s, st, SPEED_M_S) for s in moving]
        judged = statements[1:] if len(statements) > 1 else statements      # the first may hold the start of motion
        kinds = sorted({s["follows"] for s in judged})
        follows = kinds[0] if len(kinds) == 1 else ("mixed" if kinds else "none")
        statement = {"stated": True, "follows": follows, "judged_from_sweep": 1 if len(statements) > 1 else 0,
                     "sweeps": statements}
        if motion_bvh:
            def check_6():
                c = check_motion(moving[-1], st, SPEED_M_S)
                c["numbers"]["statement"] = statement
                return c
            guard("check_6", check_6)
        else:
            checks["check_6"] = {"ok": bool(moving) and follows in FOLLOWS_DECISION, "numbers": statement}
        if motion_bvh and checks.get("check_6", {}).get("ok"):
            decisions["motion"] = "bvh"
        else:
            decisions["motion"] = FOLLOWS_DECISION.get(follows, "undecided")
        stepped = base[0] + SPEED_M_S * (timeline.get_current_time() + dt - t0) - STEP_M
        op.Set(Gf.Vec3d(stepped, base[1], base[2]))
        held = []
        for frame in range(MAX_FRAMES):
            app.update()
            data, _ = sensors["vlp16"][1].get_data("generic-model-output")
            if data is not None:
                gmo = parse_generic_model_output_data(data)
                if int(gmo.numElements) > 0 and int(gmo.timestampNs) not in seen_ts["vlp16"]:
                    seen_ts["vlp16"].add(int(gmo.timestampNs))
                    held.append(_placed(_gmo_arrays(gmo, id_maps["vlp16"], parse_object_ids), sensors["vlp16"][2],
                                        tables["vlp16"]))
            if len(held) >= 3:
                break
        guard("check_9", lambda: check_step(held, st, stepped - base[0]))
    timeline.stop()
    return {"checks": checks, "numbers": numbers, "decisions": decisions, "files": files, "versions": versions}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The probe of the RTX LiDAR, the D455 product and moving captures.")
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--motion-bvh", action="store_true")
    ap.add_argument("--step-hz", type=float, default=60.0, help="the render step rate (default 60)")
    ap.add_argument("--kit-arg", action="append", default=[], help="an extra Kit argument (repeatable)")
    a = ap.parse_args(argv)
    out_dir = m4_paths.m4_folder("probe", f"run_{a.run}")
    record_path = os.path.join(m4_paths.m4_folder("checks"), f"probe_run_{a.run}.json")
    for p in (out_dir, record_path):
        if os.path.lexists(p):
            raise SystemExit(f"{paths.shown(p)} exists: {paths.rename_text(paths.shown(p))}")
    code = paths.code_hashes(*CODE_FILES)              # before the run: the record names the code that ran
    extra = isaac_app.kit_args() + (MOTION_ARGS if a.motion_bvh else []) + list(a.kit_arg)
    config = isaac_app.launch_config(extra_args=extra)
    settings = {"motion_bvh": a.motion_bvh, "step_hz": a.step_hz, "kit_args": list(a.kit_arg), "launch": config}
    began = time.perf_counter()

    def run(app) -> None:
        paths.make_folder(out_dir)
        result = run_probe(app, a.run, a.motion_bvh, out_dir, a.step_hz)
        settings["numbers"] = result["numbers"]
        settings["seconds"] = isaac_app.seconds(began)
        record = make_record(a.run, settings, result["checks"], result["decisions"], result["files"], code,
                             result.get("versions"))
        paths.make_folder(os.path.dirname(record_path))
        paths.write_new(record_path, paths.json_bytes(record, allow_nan=True))
        passed = [int(name.split("_")[1]) for name, c in result["checks"].items() if c["ok"]]
        failed = [int(name.split("_")[1]) for name, c in result["checks"].items() if not c["ok"]]
        verdict = (f"checks {_listed(passed)} passed" if passed else "no check passed") + (
            f" and check{'s' if len(failed) > 1 else ''} {_listed(failed)} failed" if failed else "")
        changed = record["settings"]["code_changed"]
        tail = f", and the code files {', '.join(changed)} changed while it ran" if changed else ""
        times = result["numbers"].get("first_frame_times") or []
        steps = np.diff(times) if len(times) > 1 else np.zeros(0)
        step_text = (f"a render step of 1/{1.0 / float(np.median(steps)):.4g} s" if len(steps) and np.median(steps) > 0
                     else "a render step not measured")
        paths.log_line(f"The probe of the RTX LiDAR, run {a.run} ({'with' if a.motion_bvh else 'without'} Motion BVH, "
                       f"{step_text} where 1/{a.step_hz:g} s was asked), "
                       f"wrote {paths.shown(record_path)}; {verdict}; it found that "
                       f"{MOTION_WORDS[result['decisions']['motion']]} and that object ids come from the generic model "
                       f"output{tail}.")
        isaac_app.say("PROBE " + json.dumps({k: c["ok"] for k, c in result["checks"].items()}))

    return isaac_app.run_session(run, config)


if __name__ == "__main__":
    sys.exit(main())
