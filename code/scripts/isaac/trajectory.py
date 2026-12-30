"""Trajectory files (M4 Task 7): a tour in its exact form and as samples, with its camera samples and the poses of
its LiDARs over their sweeps, written as <stem>.npz and <stem>.json in m4_folder('trajectories').

The robot's exact form is its command sequence (cmd, one row per 0.05 s step) and its exact start; ground_tour.pose_at
integrates it. The drone's exact form is its legs' polynomials (coeffs, seg_times, leg_index, yaw_knots) and the
gimbal's pitches per leg; drone_tour.flat_state and gimbal_profile evaluate them. The samples hold every quantity at
t = k / 200 s, each computed by evaluate, so that evaluate gives them back bit for bit. TRAJECTORY_FORMAT.md
documents the fields, units, frames and conventions.

Interface:
    SAMPLE_HZ = 200; SAMPLING_CHECK = {'camera_hz': 1.0, 'lidar_window_s': 30.0}; CODE_FILES
    camera_times(goal_times, t_end, camera_hz) -> list[float]
        sorted: k / camera_hz for k = 0, 1, 2 and so on while it is at most t_end, and every goal's time; a regular
        time within 1e-9 s of a goal's time is dropped and the goal's own time kept.
    from_ground(result, start, prof, meta, world, storey, sampling=None) -> dict
    from_drone(legs, gimbals, flights, prof, meta, world, sampling=None) -> dict
        the content {'meta', 'arrays'}. world gives floor_top(k), floor_slabs(k) and storeys; storey is the robot's
        storey. gimbals holds (pitch0_up_deg, pitch1_up_deg) per leg; meta['goals'] of the drone holds one
        {'pose': stored pose} per goal (len(legs) + 1), and a camera sample at a goal's time copies that pose.
        sampling None means SAMPLING_CHECK; otherwise exactly the keys camera_hz (a positive finite number) and
        lidar_window_s (None or a positive finite number); ValueError otherwise.
    evaluate(content, t) -> dict
        one row of every per-sample array under its name (t, p, q, v, a, omega_b, cam_p, cam_q, cam_pitch_up_deg,
        storey, crop_pose; for the robot cmd, the command of the step that holds t, and in the device profile wheel).
    quaternion(R) -> (4,) w, x, y, z with w >= 0.
    content_bytes(content) -> (npz bytes, json bytes); write(stem, content) -> (npz path, json path)
        the npz first, then the json holding its sha256; FileExistsError with paths.rename_text when either exists.

A sample's storey is the robot's storey, or for the drone the highest storey whose floor top lies below the body's
centre and whose floor slabs cover its plan position (-1 when none does). The npz's members carry a fixed zip date, so
that one tour built twice gives the same bytes. evaluate caches a content's context per pair of its arrays and its
meta (a content is not changed after it is built). It writes <stem>.npz and <stem>.json in m4_folder('trajectories')
and reads only the code files it hashes; it imports drone_tour, ground_tour, m4_paths, paths and traj_read, and
neither pxr nor Isaac Sim.
"""
from __future__ import annotations

import io
import json
import math
import os
import platform
import weakref
import zipfile

import numpy as np

import drone_tour as D
import ground_tour as GT
import m4_paths
import paths
import traj_read

SAMPLE_HZ = 200
SAMPLING_CHECK = {"camera_hz": 1.0, "lidar_window_s": 30.0}
CODE_FILES = ("drone_tour.py", "frozen.py", "ground_tour.py", "m4_paths.py", "paths.py", "traj_read.py",
              "trajectory.py")
ROW_KEYS = ("t", "p", "q", "v", "a", "omega_b", "cam_p", "cam_q", "cam_pitch_up_deg", "storey", "crop_pose")
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_CACHE: dict = {}


# ------------------------------------------------------------------------------------------------------- helpers

def _check_sampling(sampling) -> dict:
    if sampling is None:
        return dict(SAMPLING_CHECK)
    if not isinstance(sampling, dict) or set(sampling) != {"camera_hz", "lidar_window_s"}:
        raise ValueError(f"sampling must hold exactly camera_hz and lidar_window_s, got {sampling!r}")

    def positive(value) -> bool:
        return (not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
                and value > 0)

    hz, window = sampling["camera_hz"], sampling["lidar_window_s"]
    if not positive(hz):
        raise ValueError(f"camera_hz must be a positive finite number, got {hz!r}")
    if window is not None and not positive(window):
        raise ValueError(f"lidar_window_s must be None or a positive finite number, got {window!r}")
    return {"camera_hz": float(hz), "lidar_window_s": None if window is None else float(window)}


def _normalised(obj):
    """obj as it reads back from the json file (tuples become lists)."""
    return json.loads(json.dumps(obj))


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def quaternion(r) -> np.ndarray:
    """The unit quaternion (w, x, y, z), w >= 0, of a rotation matrix."""
    r = np.asarray(r, float)
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    if q[0] < 0.0:
        q = -q
    return q / np.linalg.norm(q)


def _matrix(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _inside(x: float, y: float, ring) -> bool:
    c = False
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            c = not c
    return c


def _storey_of(x: float, y: float, z: float, tops, slabs) -> int:
    for k in range(len(tops) - 1, -1, -1):
        if tops[k] < z:
            for slab in slabs[k]:
                if _inside(x, y, slab["outer"]) and not any(_inside(x, y, h) for h in slab["holes"]):
                    return k
    return -1


def camera_times(goal_times, t_end, camera_hz) -> list[float]:
    """The camera's sample times (module docstring)."""
    hz = float(camera_hz)
    goals = sorted({float(g) for g in goal_times})
    out = list(goals)
    k = 0
    while True:
        t = k / hz
        if t > t_end:
            break
        if all(abs(t - g) > 1e-9 for g in goals):
            out.append(t)
        k += 1
    return sorted(out)


def _cached(key_array, meta, build):
    """The context of a content, built once per pair of its key array and its meta (a content is not changed after it
    is built): the entry holds a weak reference to the key array, whose end removes it, and the meta itself, so that
    another meta with the same arrays gets its own context; the context never holds the key array."""
    key = (id(key_array), id(meta))
    hit = _CACHE.get(key)
    if hit is not None and hit[0]() is key_array and hit[1] is meta:
        return hit[2]
    ctx = build()
    _CACHE[key] = (weakref.ref(key_array, lambda _r, k=key, c=_CACHE: c.pop(k, None)), meta, ctx)
    return ctx


# ------------------------------------------------------------------------------------------------------ the robot

def _step_index(t: float, n_steps: int, dt: float) -> int:
    i = int(round(t / dt))
    if abs(t - i * dt) <= GT.BOUNDARY_EPS and 0 <= i <= n_steps:
        return min(i, n_steps - 1)
    return min(max(int(math.floor(t / dt)), 0), n_steps - 1)


def _robot_ctx(arrays, meta):
    def build():
        prof = meta["profile"]
        cmd = np.array(arrays["cmd"], np.float64)       # a copy: the cache's weak reference to arrays["cmd"] can end
        start = tuple(float(v) for v in meta["start"])
        storey = int(meta["storey"])
        return {"cmd": cmd, "start": start, "prof": prof, "starts": GT.step_starts(cmd, start, prof),
                "storey": storey, "top": float(meta["floor_tops"][storey]), "h": float(prof["camera_height"]),
                "device": prof["kind"] == "device", "dt": float(prof["dt"]), "n": len(cmd)}
    return _cached(arrays["cmd"], meta, build)


def _robot_row(ctx, t: float) -> dict:
    s = GT.pose_at(ctx["cmd"], ctx["start"], t, ctx["prof"], ctx["starts"])
    x, y, psi, v, w, a = s["x"], s["y"], s["psi"], s["v"], s["w"], s["a"]
    c, sn = math.cos(psi), math.sin(psi)
    top, h = ctx["top"], ctx["h"]
    q = np.array([math.cos(psi / 2.0), 0.0, 0.0, math.sin(psi / 2.0)])
    row = {"t": t, "p": np.array([x, y, top]), "q": q, "v": np.array([v * c, v * sn, 0.0]),
           "a": np.array([a * c - v * w * sn, a * sn + v * w * c, 0.0]), "omega_b": np.array([0.0, 0.0, w]),
           "cam_p": np.array([x, y, top + h]), "cam_q": q.copy(), "cam_pitch_up_deg": 0.0, "storey": ctx["storey"],
           "crop_pose": np.array([x, y, top + h, h, _wrap_deg(math.degrees(psi)), 0.0]),
           "cmd": np.array(ctx["cmd"][_step_index(t, ctx["n"], ctx["dt"])]) if ctx["n"] else np.zeros(2),
           "psi": psi, "alpha": s["alpha"]}
    if ctx["device"]:
        row["wheel"] = np.array(GT.wheel_speeds(v, w, ctx["prof"]))
    return row


# ------------------------------------------------------------------------------------------------------ the drone

def _drone_ctx(arrays, meta):
    def build():
        prof = meta["profile"]
        legs = []
        for k in range(len(arrays["yaw_knots"])):
            sel = arrays["leg_index"] == k
            legs.append(D.Leg(arrays["points"][arrays["points_leg"] == k], arrays["seg_times"][sel],
                              arrays["coeffs"][sel], arrays["yaw_knots"][k]))
        ends = np.cumsum([leg.duration for leg in legs])
        starts = np.concatenate([[0.0], ends[:-1]])
        gims = [D.gimbal_profile(leg, float(g[0]), float(g[1]), prof) for leg, g in zip(legs, arrays["gimbal"])]
        return {"legs": legs, "ends": ends, "starts": starts, "gims": gims, "prof": prof,
                "tops": [float(v) for v in meta["floor_tops"]], "slabs": meta["floor_slabs"]}
    return _cached(arrays["coeffs"], meta, build)


def _drone_row(ctx, t: float) -> dict:
    legs = ctx["legs"]
    k = min(max(int(np.searchsorted(ctx["ends"], t, side="right")), 0), len(legs) - 1)
    local = min(max(t - float(ctx["starts"][k]), 0.0), legs[k].duration)
    st = D.flat_state(legs[k], local, ctx["prof"])
    pitch_up = float(ctx["gims"][k](local))
    yaw = st["yaw"]
    p = st["p"]
    return {"t": t, "p": p, "q": quaternion(st["R"]), "v": st["v"], "a": st["a"], "omega_b": st["omega_b"],
            "cam_p": p.copy(), "cam_q": quaternion(D.camera_rotation(yaw, math.radians(pitch_up))),
            "cam_pitch_up_deg": pitch_up,
            "storey": _storey_of(float(p[0]), float(p[1]), float(p[2]), ctx["tops"], ctx["slabs"]),
            "crop_pose": np.array([p[0], p[1], p[2], math.nan, _wrap_deg(math.degrees(yaw)), -pitch_up]),
            "leg": k, "yaw": yaw}


# --------------------------------------------------------------------------------------------------------- common

def evaluate(content: dict, t: float) -> dict:
    """The exact form at time t (module docstring)."""
    meta, arrays = content["meta"], content["arrays"]
    if meta["vehicle"] == "robot":
        return _robot_row(_robot_ctx(arrays, meta), float(t))
    return _drone_row(_drone_ctx(arrays, meta), float(t))


def _pose_row(pose: dict) -> list:
    return [float(pose["x"]), float(pose["y"]), float(pose["z"]),
            math.nan if pose.get("h") is None else float(pose["h"]), float(pose["yaw_deg"]),
            float(pose["pitch_deg"]), float(pose.get("roll_deg", 0.0))]


def _samples(content, row_of, t_end) -> list:
    n = int(math.floor(t_end * SAMPLE_HZ + 1e-9)) + 1
    rows = [row_of(k / SAMPLE_HZ) for k in range(n)]
    arrays = content["arrays"]
    for key in ROW_KEYS:
        values = [r[key] for r in rows]
        arrays[key] = np.array(values, np.int64) if key == "storey" else np.array(values, np.float64)
    if "wheel" in rows[0]:
        arrays["wheel"] = np.array([r["wheel"] for r in rows], np.float64)
    return rows


def _sweeps(content, rows, row_of, rigs, limit) -> dict:
    arrays = content["arrays"]
    out = {}
    for name in sorted(rigs):
        rate = float(rigs[name]["rate_hz"])
        mount = np.asarray(rigs[name]["mount"], float)
        spans, offsets, poses = [], [0], []

        def pose_row(t):
            k = int(round(t * SAMPLE_HZ))
            r = rows[k] if 0 <= k < len(rows) and k / SAMPLE_HZ == t else row_of(t)
            sp = r["p"] + _matrix(r["q"]) @ mount
            return [t, sp[0], sp[1], sp[2], *r["q"]]

        i = 0
        while (i + 1) / rate <= limit:
            t0, t1 = i / rate, (i + 1) / rate
            block = [pose_row(t0)]
            for k in range(int(math.floor(t0 * SAMPLE_HZ)), int(math.ceil(t1 * SAMPLE_HZ)) + 1):
                tk = k / SAMPLE_HZ
                if t0 < tk < t1:
                    block.append(pose_row(tk))
            block.append(pose_row(t1))
            spans.append((t0, t1))
            poses.extend(block)
            offsets.append(len(poses))
            i += 1
        arrays[f"lidar_{name}_span"] = np.array(spans, np.float64).reshape(-1, 2)
        arrays[f"lidar_{name}_offsets"] = np.array(offsets, np.int64)
        arrays[f"lidar_{name}_poses"] = np.array(poses, np.float64).reshape(-1, 8)
        out[name] = {"rate_hz": rate, "mount": [float(v) for v in mount], "sweeps": i}
    return out


def _common_meta(meta, prof_j, sampling, t_end, world) -> dict:
    m = dict(meta)
    m.update({"format": traj_read.FORMAT, "vehicle": prof_j["vehicle"], "kind": prof_j["kind"], "profile": prof_j,
              "sampling": sampling, "sample_hz": SAMPLE_HZ, "duration_s": float(t_end), "frames": traj_read.FRAMES,
              "floor_tops": [float(world.floor_top(k)) for k in range(len(world.storeys))],
              "code": paths.code_hashes(*CODE_FILES),
              "versions": {"python": platform.python_version(), "numpy": np.__version__}})
    return m


def from_ground(result, start, prof, meta, world, storey, sampling=None) -> dict:
    """The robot tour's content (module docstring)."""
    sampling = _check_sampling(sampling)
    prof_j = _normalised(prof)
    if prof_j.get("vehicle") != "robot":
        raise ValueError("from_ground needs a robot profile")
    start = [float(v) for v in start]
    if start != [float(v) for v in result["start"]]:
        raise ValueError(f"start {start} differs from the tour's start {result['start']}")
    cmd = np.array(result["commands"], np.float64).reshape(-1, 2)
    per_s = int(round(1.0 / float(prof_j["dt"])))
    t_end = len(cmd) / per_s
    m = _common_meta(meta, prof_j, sampling, t_end, world)
    goals = []
    for g in result["goals"]:
        sl = g.get("traj_slice")
        arrival = sl[1] / per_s if g.get("status") == "captured" and sl else None
        goals.append({"id": g.get("id"), "status": g.get("status"), "goal_pose": g.get("goal_pose"),
                      "reached_pose": g.get("reached_pose"), "arrival_t": arrival})
    m.update({"start": start, "storey": int(storey), "goals": goals, "flights": None,
              "tour_script_sha256": result.get("script_sha256")})
    content = {"meta": m, "arrays": {"cmd": cmd}}
    ctx = _robot_ctx(content["arrays"], m)

    def row_of(t):
        return _robot_row(ctx, t)

    rows = _samples(content, row_of, t_end)
    times = camera_times([g["arrival_t"] for g in goals if g["arrival_t"] is not None], t_end,
                         sampling["camera_hz"])
    cam = []
    for t in times:
        r = row_of(t)
        cp = r["crop_pose"]
        cam.append([cp[0], cp[1], cp[2], cp[3], cp[4], 0.0, 0.0])
    content["arrays"]["cam_sample_t"] = np.array(times, np.float64)
    content["arrays"]["cam_sample_pose"] = np.array(cam, np.float64).reshape(-1, 7)
    mounts = {"camera": [0.0, 0.0, float(prof_j["camera_height"])]}
    if prof_j.get("depth_camera") == "d455":
        mx, my, mz = (float(v) for v in prof_j["mounts"]["d455"])
        d = []
        for t in times:
            r = row_of(t)
            psi = r["psi"]
            c, s = math.cos(psi), math.sin(psi)
            d.append([r["p"][0] + mx * c - my * s, r["p"][1] + mx * s + my * c, ctx["top"] + mz, mz,
                      r["crop_pose"][4], 0.0, 0.0])
        content["arrays"]["d455_t"] = np.array(times, np.float64)
        content["arrays"]["d455_pose"] = np.array(d, np.float64).reshape(-1, 7)
        mounts["d455"] = [mx, my, mz]
    if isinstance(prof_j.get("mounts"), dict) and "imu" in prof_j["mounts"]:
        mounts["imu"] = prof_j["mounts"]["imu"]
    window = sampling["lidar_window_s"]
    m["lidars"] = _sweeps(content, rows, row_of, prof_j["lidar_rigs"], t_end if window is None else min(window, t_end))
    m["mounts"] = mounts
    return content


def from_drone(legs, gimbals, flights, prof, meta, world, sampling=None) -> dict:
    """The drone tour's content (module docstring)."""
    sampling = _check_sampling(sampling)
    prof_j = _normalised(prof)
    if prof_j.get("vehicle") != "drone":
        raise ValueError("from_drone needs a drone profile")
    goals_in = meta.get("goals")
    if len(gimbals) != len(legs) or not isinstance(goals_in, list) or len(goals_in) != len(legs) + 1:
        raise ValueError("a drone tour needs one gimbal pair per leg and one goal per leg end")
    arrays = {"points": np.concatenate([np.asarray(leg.points, float) for leg in legs]),
              "points_leg": np.concatenate([np.full(len(leg.points), k, np.int64) for k, leg in enumerate(legs)]),
              "coeffs": np.concatenate([np.asarray(leg.coeffs, float) for leg in legs]),
              "seg_times": np.concatenate([np.asarray(leg.seg_times, float) for leg in legs]),
              "leg_index": np.concatenate([np.full(len(leg.seg_times), k, np.int64) for k, leg in enumerate(legs)]),
              "yaw_knots": np.array([np.asarray(leg.yaw_knots, float) for leg in legs]),
              "gimbal": np.array(gimbals, np.float64).reshape(-1, 2)}
    m = dict(meta)
    m["profile"] = prof_j
    m["floor_tops"] = [float(world.floor_top(k)) for k in range(len(world.storeys))]
    m["floor_slabs"] = [[{"outer": [[float(x), float(y)] for x, y in outer],
                          "holes": [[[float(x), float(y)] for x, y in h] for h in holes]}
                         for outer, holes in world.floor_slabs(k)] for k in range(len(world.storeys))]
    content = {"meta": m, "arrays": arrays}
    ctx = _drone_ctx(arrays, m)
    t_end = float(ctx["ends"][-1])
    m.update(_common_meta({}, prof_j, sampling, t_end, world))
    arrivals = [0.0] + [float(v) for v in ctx["ends"]]
    m["goals"] = [{"pose": dict(g["pose"]), "arrival_t": t} for g, t in zip(goals_in, arrivals)]
    m["flights"] = [[int(i) for i in f] for f in flights]
    m["profile"] = prof_j

    def row_of(t):
        return _drone_row(ctx, t)

    rows = _samples(content, row_of, t_end)
    times = camera_times(arrivals, t_end, sampling["camera_hz"])
    cam = []
    for t in times:
        if t in arrivals:
            cam.append(_pose_row(m["goals"][arrivals.index(t)]["pose"]))
        else:
            cp = row_of(t)["crop_pose"]
            cam.append([cp[0], cp[1], cp[2], math.nan, cp[4], cp[5], 0.0])
    arrays["cam_sample_t"] = np.array(times, np.float64)
    arrays["cam_sample_pose"] = np.array(cam, np.float64).reshape(-1, 7)
    window = sampling["lidar_window_s"]
    m["lidars"] = _sweeps(content, rows, row_of, prof_j["lidar_rigs"], t_end if window is None else min(window, t_end))
    mounts = {"camera": [0.0, 0.0, 0.0]}
    if isinstance(prof_j.get("mounts"), dict) and "imu" in prof_j["mounts"]:
        mounts["imu"] = prof_j["mounts"]["imu"]
    m["mounts"] = mounts
    return content


def _npz(arrays: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(name + ".npy", date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            z.writestr(info, paths.npy_bytes(np.asarray(arr)))
    return buf.getvalue()


def content_bytes(content: dict) -> tuple[bytes, bytes]:
    """The npz and json bytes that write writes."""
    npz = _npz(content["arrays"])
    meta = dict(content["meta"])
    meta["npz_sha256"] = paths.sha256(npz)
    return npz, paths.json_bytes(meta)


def write(stem: str, content: dict) -> tuple[str, str]:
    """<stem>.npz then <stem>.json in m4_folder('trajectories'); never overwrites (module docstring)."""
    if not paths.is_plain(stem):
        raise ValueError(f"{stem!r} is not a plain file stem")
    folder = m4_paths.m4_folder("trajectories")
    npz_path = os.path.join(folder, stem + ".npz")
    json_path = os.path.join(folder, stem + ".json")
    for p in (npz_path, json_path):
        if os.path.exists(p):
            raise FileExistsError(f"{p} exists: {paths.rename_text(p)}")
    npz, js = content_bytes(content)
    paths.make_folder(folder)
    paths.write_new(npz_path, npz)
    paths.write_new(json_path, js)
    return npz_path, json_path
