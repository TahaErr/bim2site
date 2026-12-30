"""The reader of M4's trajectory files (M4 Task 7), for this tool and for the converters of other simulations.

A trajectory is two files in m4_folder('trajectories'): <stem>.npz with the arrays and <stem>.json with the meta
data, written last and holding the npz's sha256. TRAJECTORY_FORMAT.md documents every field.

Interface:
    FORMAT = 'm4-trajectory-1'
    FRAMES = {'base': 'base_link', 'camera': 'camera_link', 'optical': 'camera_optical'}
    POSE_KEYS = ('x', 'y', 'z', 'h', 'yaw_deg', 'pitch_deg', 'roll_deg'), the pose form of meta.json
    read(stem: str) -> dict
        {'meta': dict, 'arrays': dict} of <stem>.json and <stem>.npz, both read through paths.read_bytes (the guards);
        ValueError naming the file when the json's format is not FORMAT or the npz's sha256 differs from the json's.
    camera_samples(content) -> list[dict]
        [{t, pose}] with pose in the pose form of meta.json (h None where the array holds NaN), as
        camera.usd_camera_matrix takes it.
    d455_samples(content) -> list[dict]
        the same for the depth camera, [] when the tour has none.
    sweep_poses(content, sensor: str) -> list[dict]
        [{t0, t1, poses}] for each stored sweep of the LiDAR, poses (K, 8): time, x, y, z and the quaternion w, x, y,
        z of the sensor, the first row at t0, the last at t1 and the rows between on the 200 Hz grid.

traj_read imports only the standard library, numpy, paths and m4_paths.
"""
from __future__ import annotations

import math
import os

import numpy as np

import m4_paths
import paths

FORMAT = "m4-trajectory-1"
FRAMES = {"base": "base_link", "camera": "camera_link", "optical": "camera_optical"}
POSE_KEYS = ("x", "y", "z", "h", "yaw_deg", "pitch_deg", "roll_deg")


def read(stem: str) -> dict:
    """The meta and arrays of a trajectory (module docstring)."""
    if not paths.is_plain(stem):
        raise ValueError(f"{stem!r} is not a plain file stem")
    folder = m4_paths.m4_folder("trajectories")
    json_path = os.path.join(folder, stem + ".json")
    npz_path = os.path.join(folder, stem + ".npz")
    meta = paths.decode_json(paths.read_bytes(json_path), json_path)
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise ValueError(f"{json_path}: format {meta.get('format') if isinstance(meta, dict) else None!r}, "
                         f"expected {FORMAT!r}")
    data = paths.read_bytes(npz_path)
    if paths.sha256(data) != meta.get("npz_sha256"):
        raise ValueError(f"{npz_path}: sha256 {paths.sha256(data)} differs from the json's {meta.get('npz_sha256')}")
    arrays = paths.decode_npz(data, npz_path)
    return {"meta": {k: v for k, v in meta.items() if k != "npz_sha256"}, "arrays": arrays}


def _pose(row) -> dict:
    out = {}
    for key, value in zip(POSE_KEYS, row):
        value = float(value)
        out[key] = None if key == "h" and math.isnan(value) else value
    return out


def camera_samples(content) -> list[dict]:
    """[{t, pose}] of the camera samples (module docstring)."""
    a = content["arrays"]
    return [{"t": float(t), "pose": _pose(row)} for t, row in zip(a["cam_sample_t"], a["cam_sample_pose"])]


def d455_samples(content) -> list[dict]:
    """[{t, pose}] of the depth camera's samples, [] without a depth camera."""
    a = content["arrays"]
    if "d455_t" not in a:
        return []
    return [{"t": float(t), "pose": _pose(row)} for t, row in zip(a["d455_t"], a["d455_pose"])]


def sweep_poses(content, sensor: str) -> list[dict]:
    """[{t0, t1, poses}] of a LiDAR's stored sweeps (module docstring)."""
    a = content["arrays"]
    key = f"lidar_{sensor}"
    if key + "_span" not in a:
        raise ValueError(f"the trajectory has no LiDAR {sensor!r}")
    span, offsets, poses = a[key + "_span"], a[key + "_offsets"], a[key + "_poses"]
    return [{"t0": float(span[i, 0]), "t1": float(span[i, 1]), "poses": np.array(poses[offsets[i]:offsets[i + 1]])}
            for i in range(len(span))]
