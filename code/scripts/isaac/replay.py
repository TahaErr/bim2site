"""Tour runs in Isaac Sim 6.2 (M4 Task 18, GPU): a stored tour's camera samples, LiDAR sweeps and D455 frames captured
on the M3 draw stage that the tour belongs to.

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/replay.py --tour <tour> --variant carryover|full
        --pass flat|colour|tie --mode moving|static|hold|repeat [--limit N]

A tour is a trajectory of m4_folder('trajectories') (traj_read.read): its meta names the dataset and the draw, whose M3
stages (render_frames.load_stage, in the variant given) the run opens. The flat pass opens the flat stage (true
geometry: no inset, no light) and gives the camera's labels and depth, the D455's depth and labels and the LiDARs'
returns; the colour pass opens the inset stage (its sun and sky) and gives the camera's colour, as M3's inset pass does.
The tie pass (the M4 addendum of 12 Dec 2026) opens the inset stage too, whose tie inset (and panel
inset) settles coplanar faces in the browser's order, and gives what the flat pass gives, with the label product alone
(no rgb product): Task 19 takes from it the labels on coplanar faces (tie_rule), while depth and ranges stay the flat
pass's. Noise is never added here (Task 19 adds it).

The plan (plan_run, engine-free) holds the camera samples, the LiDAR sweeps (only in a flat or tie pass that is not
static) and the D455 frames (only in the flat and tie passes of a tour that has them, the robot's device tour); the tie
pass's plan equals the flat pass's but for its pass and flavour, so that its frames, D455 frames and returns pair with
the flat pass's. The render step divides every LiDAR turn of the tour's profile (STEP_HZ: 1/50 s for the device
profiles, whose LiDARs turn at 10 and 25 Hz, and 1/60 s for the browser profiles, at 10 and 15 Hz; the probe's ruling
for Task 18), so each stored sweep spans whole render frames from the tour's start. Every stored sweep runs whole, and
no sweep is split or dropped. A camera sample whose time lies inside a sweep of any LiDAR is captured at the next time
when no sweep is in progress (the next frame boundary common to the running LiDARs), posed at its own time; captures
take a zero time step (isaac_app.capture and capture_products step the renderer with delta_time 0 and pause the
timeline). A sample after the last sweep is captured once the timeline has stopped. With a limit (pre-flight M29) the
plan keeps the first limit samples and the sweeps that end by the last kept sample's capture time; mode 'repeat' is a
moving run with a limit.

The poses set per render frame (frame_poses): in mode 'moving' and 'repeat' each LiDAR is posed once per render frame
at the frame's middle time (the probe's decision frame_pose: RTX casts a frame's share of a sweep from the pose set
before that frame's update), from trajectory.evaluate and the LiDAR's mount as trajectory.py places it; in mode 'hold'
each LiDAR keeps the first stored row of its sweep (the browser's held cast, pre-flight M16). The poses are recorded
per frame in frames.npz, from which Task 19 places each return.

The events (schedule, drive) run in time order: the samples at a frame boundary, then the frame; after the last planned
frame, frames run on (the poses held) until every planned sweep has arrived, at most DRAIN_MAX_FRAMES of them, since a
sweep arrives one frame after it ends (probe run 14); then the timeline pauses and the samples after the window are
captured. Before the captures at a boundary that ends sweeps, the timeline is held (paused, one update, no time step;
ops.hold) until every planned sweep that ends there has arrived, at most HOLD_MAX_UPDATES times, else a Refusal:
diagnostic run 1 found that a held update delivers such a sweep whole, while a camera capture made before its delivery
hands it on, and hands it on again after it, with the times of the LMS111's first frame shifted by one frame (its beams
fall outside the sector), and that captures inside a sweep leave it whole; a re-sent sweep carries its first timestamp
and is not taken twice. Each sample follows render_frames' order: the pose (the vehicle camera and, in the flat and tie
passes of the device robot tour, the D455), SETTLE_CAPTURES settle captures, two checked captures, the repeat rule (both
ids, their maps and depth as bytes in every pass, pre-flight M28; the D455's too; the HDR rule in the colour pass) and
the stale rule between samples whose camera poses differ (the D455's between differing D455 poses). A sweep is
identified by its timestamp (sweep_index: the start of a stored sweep within 1 us or RTX's drift, else a Refusal); it is
placed on its beam table (probe_lidar's add_columns and place_beams), must pass check_beams, and the share of its hits
whose object id has no prim in the StableIdMap (read for every sweep) must stay at most NO_PRIM_SHARE, else a Refusal;
each return's element and class come from element_of.

Outputs, in run_folder(variant, tour, pass, mode) = m4_folder('tour_runs', variant, tour, '<pass>-<mode>'), which must
not exist (check_new): camera/<i>/ (the flat and tie passes: labels.npz with sem and inst as uint32 and depth as
float32, labels.json with the semantic and instance idToLabels, and flat.json or tie.json last (PASS_FILES); the colour
pass: raw.npz, hdr.npy, labels.json and meta.json as render_frames' inset pass writes them, meta.json with the tour's
fields added and the exposure null, since Task 19 sets it, pre-flight M15), d455/<i>.npz (depth float32, sem and inst
uint32) with d455/<i>.json (the idToLabels, the pose and the record), lidar/<sensor>/<i>.npz (lidar_model.RETURN_ARRAYS
in beam order: points in the sensor frame, ranges, channel, column, time offset, |cos incidence|, element id and class),
frames.npz (per render frame: t_start, t_end, drain, the timeline's time after the frame and per LiDAR t_pose and pose
x, y, z, qw, qx, qy, qz) and run.json last (pre-flight M27: the tour, variant, pass, mode, limit, the samples and sweeps
captured, the probe record's path, sha256 and decisions (M23), the launch, the code hashes and versions). One LOG.md
line per run names the tour in words with its frames, sweeps, refusals and seconds; a refused run logs its cause in
words and what it had written (stop_words), without the refusal's codes.

Before start() it checks, and stops with SystemExit on: the arguments, the tour (traj_read.read), a carry-over run with
the device profile (check_variant), the plan, the run folder (check_new), the pinned probe record (PROBE_RECORD with
PROBE_SHA256, probe_decisions), the rgb product in the colour pass (render_frames.rgb_choice), frames.json and the
dataset (render_frames.load_frames), the draw's stage (render_frames.load_stage) and the isaacsim version. Runs with
sweeps launch with the probe's run-loop arguments (run_loop_args); Motion BVH is never set, since the probe decided
frame_pose. The LiDAR, D455 and timing edits go into the session layer; the stage is never saved. After start() a
failed check raises isaac_app.Refusal: one STOP line and exit code 1.

Interface (engine-free unless stated): PASSES, MODES, FLAVOUR, LABEL_PASSES, PASS_FILES, STEP_HZ, PROBE_RECORD,
PROBE_SHA256, RETURN_FIELDS, NO_PRIM_CLASS, NO_PRIM_SHARE, DRAIN_MAX_FRAMES, HOLD_MAX_UPDATES, CODE_FILES;
plan_run(content, pass_, mode, limit=None) -> dict; schedule(plan) -> list; frame_poses(plan, content, pose_at=None) ->
{sensor: {t_pose, pose}}; sensor_pose(row, mount) -> (7,); sample_record(sample) -> dict; take_sample(ops, sample, d455,
pass_, previous, between=None) -> dict; drive(plan, ops, poses, on_sample, on_sweep) -> dict; sweep_index(plan, sensor,
timestamp_ns) -> int; run_folder(variant, tour, pass_, mode) -> str; _label_files(result, record, pass_) -> {name:
bytes}; check_new(folder); check_variant(meta, variant); element_of(prim_path, manifests) -> (element id, class code);
return_arrays(sweep, manifests) -> dict; no_prim_share(sweep) -> float; check_sweep(name, i, sweep, table, manifests) ->
(arrays, stats); probe_decisions() -> dict; run_loop_args(step_hz) -> list; tour_words(meta) -> str; run_words(prep) ->
str; sweep_words(counts) -> str; REFUSAL_WORDS; stop_words(prep, error, written, seconds) -> str; parse_args(argv),
prepare(args) -> dict, main(argv) -> int; Engine and run_tour(app, prep, began) inside Isaac Sim.

It reads the tour, frames.json, the dataset's config.json, the draw's manifests (encode.load_draw), the probe record and
the stage, and writes only in its run folder and LOG.md, all through the guards of paths. It imports at module level
the standard library, numpy, camera, isaac_app, m4_paths, paths, profiles, render_frames (with frame_ref) and
traj_read, and inside its functions depth_cam, encode, labels, lidar_model, probe_lidar (its validated GMO reader,
placement and beam check), scene_usd and trajectory, and the engine's modules after start().
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

import camera
import isaac_app
import m4_paths
import paths
import profiles
import render_frames
import traj_read

PASSES = ("flat", "colour", "tie")
MODES = ("moving", "static", "hold", "repeat")
FLAVOUR = {"flat": "flat", "colour": "inset", "tie": "inset"}
LABEL_PASSES = ("flat", "tie")         # the passes that give the data's labels, depth, D455 frames and sweeps
PASS_FILES = {"flat": ("labels.npz", "labels.json", "flat.json"), "colour": render_frames.PASSES["inset"],
              "tie": ("labels.npz", "labels.json", "tie.json")}
STEP_HZ = {"device": 50, "browser": 60}
PROBE_RUN = 15                 # run 14 until the final review of M4 turned the VLP-16 and the OS0-32 clockwise
PROBE_RECORD = f"probe_run_{PROBE_RUN}.json"
PROBE_SHA256 = "a9bef393004ee3c7176843ca96fdb109cd09287dae2d0f75e1c899b263d36192"
RETURN_FIELDS = ("points", "ranges", "channel", "column", "time_offset_s", "cos_incidence", "element", "cls", "hit")
NO_PRIM_CLASS = -1                     # the class of a hit whose object id has no prim in the StableIdMap
NO_PRIM_SHARE = 0.001                  # the largest share of a sweep's hits without a prim
DRAIN_MAX_FRAMES = 8                   # frames after the last planned frame before a planned sweep counts as lost
HOLD_MAX_UPDATES = 4                   # held updates before the captures at a boundary until its sweeps have arrived
TOUR_PATH = "/World/Tour"
D455_PATH = TOUR_PATH + "/D455"
D455_STALE = "the D455 frame equals the previous one"
SENSOR_WORDS = {"vlp16": "the VLP-16", "lms111": "the LMS111", "os0_32": "the OS0-32",
                "ugv_3d": "the browser's 3D LiDAR",
                "ugv_2d": "the browser's 2D LiDAR", "drone_3d": "the browser's drone LiDAR"}
CODE_FILES = ("camera.py", "depth_cam.py", "drone_tour.py", "encode.py", "frame_ref.py", "frozen.py", "ground_tour.py",
              "inset.py", "isaac_app.py", "jsnum.py", "labels.py", "lidar_model.py", "look.py", "m4_paths.py",
              "paths.py", "probe_lidar.py", "profiles.py", "render_frames.py", "replay.py", "scene_pkg.py",
              "scene_usd.py", "traj_read.py", "trajectory.py")


# ----------------------------------------------------------------------------------------------------------- the plan

def _frames_per_sweep(step: int, rate: float, name: str) -> int:
    n = step / rate
    if abs(n - round(n)) > 1e-9 or round(n) < 1:
        raise ValueError(f"{rate} Hz of the LiDAR {name} does not divide the render step of 1/{step} s into whole "
                         "frames")
    return int(round(n))


def _inside(t: float, sweeps: dict) -> bool:
    return any(s["t0"] + 1e-9 < t < s["t1"] - 1e-9 for rows in sweeps.values() for s in rows)


def _free(b: int, sweeps: dict) -> bool:
    """True when no sweep is in progress at frame boundary b: every LiDAR is between two sweeps or past its last."""
    for rows in sweeps.values():
        if rows and b < rows[-1]["last_frame"]:
            n = rows[0]["last_frame"] - rows[0]["first_frame"]
            if b % n:
                return False
    return True


def plan_run(content, pass_: str, mode: str, limit: int | None = None) -> dict:
    """The run's plan (module docstring): {"tour", "vehicle", "kind", "pass", "mode", "limit", "flavour", "step_hz",
    "samples" [{index, key, t, pose, capture_t, boundary (the frame boundary it is captured at, None after the
    window or without sweeps)}], "d455" [{index, key, t, pose}], "sweeps" {sensor: [{index, t0, t1, first_frame,
    last_frame}]}, "rates", "mounts", "frames" (the planned render frames)}. ValueError for an unknown pass or mode, a
    repeat without a limit, a limit below 1, a LiDAR rate that does not divide the step, a sweep that does not span
    whole frames from the tour's start and D455 samples at other times than the camera samples. The tie pass plans as
    the flat pass, with its own pass and flavour."""
    if pass_ not in PASSES:
        raise ValueError(f"{pass_!r} is not a pass ({paths.joined(list(PASSES))})")
    if mode not in MODES:
        raise ValueError(f"{mode!r} is not a mode ({paths.joined(list(MODES))})")
    if mode == "repeat" and limit is None:
        raise ValueError("mode 'repeat' needs a limit (--limit N)")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"the limit {limit!r} is not a whole number of at least 1")
    meta = content["meta"]
    if meta.get("kind") not in STEP_HZ:
        raise ValueError(f"the tour's profile kind {meta.get('kind')!r} is not one of {list(STEP_HZ)}")
    step = STEP_HZ[meta["kind"]]
    sweeps, rates, mounts = {}, {}, {}
    if pass_ in LABEL_PASSES and mode != "static":
        for name in sorted(meta.get("lidars") or {}):
            rate = float(meta["lidars"][name]["rate_hz"])
            n = _frames_per_sweep(step, rate, name)
            rows = []
            for i, sw in enumerate(traj_read.sweep_poses(content, name)):
                f0, f1 = sw["t0"] * step, sw["t1"] * step
                if (abs(f0 - round(f0)) > 1e-6 or abs(f1 - round(f1)) > 1e-6 or round(f0) != i * n
                        or round(f1) != (i + 1) * n):
                    raise ValueError(f"sweep {i} of the LiDAR {name} ({sw['t0']} to {sw['t1']} s) does not span whole "
                                     f"render frames of 1/{step} s from the tour's start")
                rows.append({"index": i, "t0": sw["t0"], "t1": sw["t1"], "first_frame": i * n,
                             "last_frame": (i + 1) * n})
            sweeps[name], rates[name] = rows, rate
            mounts[name] = [float(v) for v in meta["lidars"][name]["mount"]]
    window = max((rows[-1]["last_frame"] for rows in sweeps.values() if rows), default=0)
    samples = []
    for i, s in enumerate(traj_read.camera_samples(content)):
        t, boundary, capture_t = s["t"], None, s["t"]
        if window and t <= window / step + 1e-9:
            boundary = int(math.ceil(t * step - 1e-6))
            while not _free(boundary, sweeps):
                boundary += 1
            if _inside(t, sweeps):
                capture_t = boundary / step
        samples.append({"index": i, "key": str(i), "t": t, "pose": s["pose"], "capture_t": capture_t,
                        "boundary": boundary})
    d455 = []
    if pass_ in LABEL_PASSES:
        found = traj_read.d455_samples(content)
        if found and [d["t"] for d in found] != [s["t"] for s in samples]:
            raise ValueError("the tour's D455 samples lie at other times than its camera samples")
        d455 = [{"index": i, "key": str(i), "t": d["t"], "pose": d["pose"]} for i, d in enumerate(found)]
    if limit is not None:
        samples, d455 = samples[:limit], d455[:limit]
        last = samples[-1]["capture_t"]
        sweeps = {name: [s for s in rows if s["t1"] <= last + 1e-9] for name, rows in sweeps.items()}
    frames = max((rows[-1]["last_frame"] for rows in sweeps.values() if rows), default=0)
    return {"tour": meta.get("tour"), "vehicle": meta.get("vehicle"), "kind": meta["kind"], "pass": pass_,
            "mode": mode, "limit": limit, "flavour": FLAVOUR[pass_], "step_hz": step, "samples": samples,
            "d455": d455, "sweeps": sweeps, "rates": rates, "mounts": mounts, "frames": frames}


def schedule(plan: dict) -> list:
    """The run's events in time order: ("sample", index) at its frame boundary before ("frame", f), then ("drain",)
    when the plan has frames, then the samples after the window (or every sample of a run without sweeps)."""
    at, later = {}, []
    for s in plan["samples"]:
        (later if s["boundary"] is None else at.setdefault(s["boundary"], [])).append(s["index"])
    events = []
    for b in range(plan["frames"] + 1):
        events += [("sample", i) for i in at.get(b, [])]
        if b < plan["frames"]:
            events.append(("frame", b))
    if plan["frames"]:
        events.append(("drain",))
    return events + [("sample", i) for i in later]


def _rotation(q) -> np.ndarray:
    """The rotation matrix of the quaternion w, x, y, z, by trajectory.py's formula."""
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def sensor_pose(row, mount) -> np.ndarray:
    """x, y, z, qw, qx, qy, qz of a sensor mounted at mount on the body whose row (trajectory.evaluate's) holds p and
    q: p + R(q) mount and q, as trajectory._sweeps places a LiDAR."""
    p, q = np.asarray(row["p"], np.float64), np.asarray(row["q"], np.float64)
    sp = p + _rotation(q) @ np.asarray(mount, np.float64)
    return np.array([sp[0], sp[1], sp[2], q[0], q[1], q[2], q[3]], np.float64)


def frame_poses(plan: dict, content, pose_at=None) -> dict:
    """{sensor: {"t_pose": (F,), "pose": (F, 7)}} of the plan's F render frames (module docstring); {} without frames.
    pose_at(t) gives the body's row at t (trajectory.evaluate at t, clamped to the tour's duration, by default)."""
    count, step = plan["frames"], plan["step_hz"]
    if not count:
        return {}
    out = {}
    if plan["mode"] == "hold":
        for name, rows in plan["sweeps"].items():
            stored = traj_read.sweep_poses(content, name)
            n = rows[0]["last_frame"] - rows[0]["first_frame"]
            t_pose, pose = np.empty(count, np.float64), np.empty((count, 7), np.float64)
            for f in range(count):
                i = f // n
                if i < len(rows):
                    t_pose[f], pose[f] = rows[i]["t0"], stored[i]["poses"][0, 1:8]
                else:                                  # past this LiDAR's last sweep: its last stored row
                    t_pose[f], pose[f] = rows[-1]["t1"], stored[len(rows) - 1]["poses"][-1, 1:8]
            out[name] = {"t_pose": t_pose, "pose": pose}
        return out
    if pose_at is None:
        import trajectory
        end = float(content["meta"]["duration_s"])

        def pose_at(t):
            return trajectory.evaluate(content, min(max(t, 0.0), end))
    times = np.array([(f + 0.5) / step for f in range(count)], np.float64)
    rows_at = [pose_at(float(t)) for t in times]
    for name in plan["sweeps"]:
        mount = plan["mounts"][name]
        out[name] = {"t_pose": times.copy(), "pose": np.array([sensor_pose(r, mount) for r in rows_at], np.float64)}
    return out


# ------------------------------------------------------------------------------------------------- samples and events

def sample_record(sample: dict) -> dict:
    """The record that render_frames' helpers take for a sample (pre-flight M15): its key, its pose unchanged and the
    exposure None, which Task 19 sets."""
    return {"key": sample["key"], "pose": sample["pose"], "exposure": None}


def take_sample(ops, sample: dict, d455: dict | None, pass_: str, previous: dict | None, between=None) -> dict:
    """One camera sample through ops (the engine, or a stand-in): ops.pose(record, d455 record), SETTLE_CAPTURES
    ops.settle(), two ops.checked(key), between() after each capture; then the repeat rule, the stale rule against
    previous ({pose, kept, d455_pose, d455_kept} of the sample before, None for the first) and the settle labels.
    isaac_app.Refusal with the sample's key when a rule fails. Returns {record, kept, settle, readings, seconds} and
    in the colour pass hdr_repeat (render_frames.hdr_repeat of the two checked captures)."""
    record = sample_record(sample)
    key = record["key"]
    began = time.perf_counter()
    ops.pose(record, None if d455 is None else sample_record(d455))
    settle = []
    for _ in range(render_frames.SETTLE_CAPTURES):
        settle.append(ops.settle())
        if between is not None:
            between()
    first, _ = ops.checked(key)
    if between is not None:
        between()
    kept, readings = ops.checked(key)
    if between is not None:
        between()
    seconds = isaac_app.seconds(began)
    difference = render_frames.repeat_difference(first, kept, "inset")
    if difference is None and pass_ == "colour":
        difference = render_frames.hdr_difference(first["hdr"], kept["hdr"])
    if difference is None and d455 is not None:
        found = render_frames.repeat_difference(first["d455"], kept["d455"], "inset")
        difference = None if found is None else "the D455: " + found
    if difference is not None:
        raise isaac_app.Refusal(difference, key)
    if previous is not None and previous["pose"] != sample["pose"]:
        if render_frames.is_stale(previous["kept"]["depth"], kept["depth"]):
            raise isaac_app.Refusal(render_frames.STALE, key)
        if pass_ == "colour" and render_frames.hdr_stale(previous["kept"]["hdr"], kept["hdr"]):
            raise isaac_app.Refusal(render_frames.STALE_RGB, key)
    if (d455 is not None and previous is not None and previous.get("d455_pose") is not None
            and previous["d455_pose"] != d455["pose"]
            and render_frames.is_stale(previous["d455_kept"]["depth"], kept["d455"]["depth"])):
        raise isaac_app.Refusal(D455_STALE, key)
    labels_found = render_frames.settle_labels(settle[0], kept, None if previous is None else previous["kept"])
    result = {"record": record, "kept": kept, "settle": {"captures": render_frames.SETTLE_CAPTURES,
                                                         "labels": labels_found},
              "readings": readings, "seconds": seconds}
    if pass_ == "colour":
        result["hdr_repeat"] = render_frames.hdr_repeat(first["hdr"], kept["hdr"])
    return result


def sweep_index(plan: dict, sensor: str, timestamp_ns) -> int:
    """The index of the stored sweep that a LiDAR output starting at timestamp_ns is: round(t rate) when t lies within
    the tolerance of that sweep's start i / rate; isaac_app.Refusal otherwise. The tolerance is 1 us, or, once it is
    larger, the drift of RTX's whole-nanosecond sweep period by sweep i, i (1e9 / rate - floor(1e9 / rate)) + 1 ns:
    RTX stamps a 15 Hz sweep i at i x 66666666 ns, 0.67 ns per sweep before i / rate (the known issue of Task 18,
    fixed before the data generation; 36 us after an hour, far inside a sweep)."""
    rate = float(plan["rates"][sensor])
    ns = int(timestamp_ns)
    i = int(round(ns * 1e-9 * rate))
    period = 1e9 / rate
    tolerance = max(1000.0, i * (period - math.floor(period)) + 1.0)
    if i < 0 or abs(ns - i * period) > tolerance:
        raise isaac_app.Refusal(f"a sweep of the LiDAR {sensor} began at {ns * 1e-9!r} s, not at a sweep's start of "
                                f"the tour (every {1 / rate!r} s from 0)", f"lidar {sensor}")
    return i


def drive(plan: dict, ops, poses: dict, on_sample, on_sweep) -> dict:
    """The run's events (schedule) through ops: ops.frame(f, {sensor: pose} or None for a frame that holds the poses),
    ops.hold() (an update with the timeline held) before the captures at a boundary until every planned sweep that
    ends by it has arrived, ops.received() -> [(sensor, sweep)] after every frame, hold and capture, ops.pause() after
    the drain, and the samples through take_sample; on_sweep(sensor, index, sweep) for each planned sweep as it
    arrives (a sweep beyond the plan is counted, not handed on) and on_sample(sample, result) after each sample.
    isaac_app.Refusal for a sweep that arrives twice, for planned sweeps that have not arrived after HOLD_MAX_UPDATES
    holds at a boundary or DRAIN_MAX_FRAMES frames after the last planned frame. Returns {"frames": {t_start, t_end,
    drain and per sensor <sensor>_t_pose and <sensor>_pose}, "sweeps": {sensor: count}, "extra": {sensor: count},
    "samples": count, "drain_frames": count, "holds": count}."""
    step, count = plan["step_hz"], plan["frames"]
    planned = {name: len(rows) for name, rows in plan["sweeps"].items()}
    got = {name: set() for name in planned}
    extra = {name: 0 for name in planned}
    d455 = {d["index"]: d for d in plan["d455"]}
    rows = {"t_start": [], "t_end": [], "drain": []}
    held = {name: ([], []) for name in poses}
    current = {}

    def collect():
        for name, sweep in ops.received():
            i = sweep_index(plan, name, sweep["timestamp_ns"])
            if i >= planned.get(name, 0):
                extra[name] = extra.get(name, 0) + 1
                continue
            if i in got[name]:
                raise isaac_app.Refusal(f"sweep {i} of the LiDAR {name} arrived twice", f"lidar {name}")
            on_sweep(name, i, sweep)
            got[name].add(i)

    def frame(f: int, drain: bool):
        if drain:
            ops.frame(f, None)
        else:
            current.update({name: (poses[name]["t_pose"][f], poses[name]["pose"][f]) for name in poses})
            ops.frame(f, {name: current[name][1] for name in poses})
        rows["t_start"].append(f / step)
        rows["t_end"].append((f + 1) / step)
        rows["drain"].append(drain)
        for name in poses:
            held[name][0].append(current[name][0])
            held[name][1].append(current[name][1])
        collect()

    def missing_by(b: int) -> dict:
        return {name: [s["index"] for s in rows if s["last_frame"] <= b and s["index"] not in got[name]]
                for name, rows in plan["sweeps"].items()}

    def missing_text(missing: dict) -> str:
        return "; ".join(f"the LiDAR {name}: sweeps {', '.join(map(str, m[:10]))}"
                         + (f" and {len(m) - 10} more" if len(m) > 10 else "") for name, m in missing.items() if m)

    def wait_for(b: int) -> None:
        nonlocal holds
        tries = 0
        while any(missing_by(b).values()):
            if tries >= HOLD_MAX_UPDATES:
                raise isaac_app.Refusal(f"planned sweeps did not arrive before the captures at {b / step!r} s "
                                        f"({missing_text(missing_by(b))}) after {HOLD_MAX_UPDATES} updates with the "
                                        "timeline held", "lidar")
            ops.hold()
            holds += 1
            tries += 1
            collect()

    previous, done, drained, holds, waited = None, 0, 0, 0, None
    for event in schedule(plan):
        if event[0] == "frame":
            frame(event[1], False)
        elif event[0] == "drain":
            while any(len(got[name]) < planned[name] for name in planned):
                if drained >= DRAIN_MAX_FRAMES:
                    raise isaac_app.Refusal(f"planned sweeps never arrived ({missing_text(missing_by(count))}) within "
                                            f"{DRAIN_MAX_FRAMES} frames after the last planned frame", "lidar")
                frame(count + drained, True)
                drained += 1
            ops.pause()
        else:
            sample = plan["samples"][event[1]]
            if sample["boundary"] and sample["boundary"] != waited:
                wait_for(sample["boundary"])
                waited = sample["boundary"]
            d = d455.get(sample["index"])
            result = take_sample(ops, sample, d, plan["pass"], previous, between=collect)
            on_sample(sample, result)
            previous = {"pose": sample["pose"], "kept": result["kept"], "d455_pose": None if d is None else d["pose"],
                        "d455_kept": result["kept"].get("d455")}
            done += 1
    frames = {key: np.array(values, bool if key == "drain" else np.float64) for key, values in rows.items()}
    for name in poses:
        frames[f"{name}_t_pose"] = np.array(held[name][0], np.float64).reshape(-1)
        frames[f"{name}_pose"] = np.array(held[name][1], np.float64).reshape(-1, 7)
    return {"frames": frames, "sweeps": {name: len(got[name]) for name in planned}, "extra": extra, "samples": done,
            "drain_frames": drained, "holds": holds}


# ----------------------------------------------------------------------------------------- folders, prims and records

def run_folder(variant: str, tour: str, pass_: str, mode: str) -> str:
    """m4_folder('tour_runs', variant, tour, '<pass>-<mode>'); ValueError for an unknown variant, pass or mode and,
    through m4_paths, for a tour that is not a plain name."""
    if variant not in paths.VARIANTS or pass_ not in PASSES or mode not in MODES:
        raise ValueError(f"no run folder for the variant {variant!r}, the pass {pass_!r} and the mode {mode!r}")
    return m4_paths.m4_folder("tour_runs", variant, tour, f"{pass_}-{mode}")


def check_new(folder: str) -> None:
    """SystemExit with paths.rename_text when the run folder exists: a run never writes into an earlier run's
    folder."""
    if os.path.lexists(folder):
        raise SystemExit(f"{paths.shown(folder)} exists: {paths.rename_text(paths.shown(folder))}")


def check_variant(meta: dict, variant: str) -> None:
    """SystemExit for a carry-over run of a device tour: a carry-over check never runs with the device profile."""
    if variant == "carryover" and meta.get("kind") == "device":
        raise SystemExit("a carry-over run never uses the device profile; run the device tours on the full variant")


def element_of(prim_path: str, manifests: dict) -> tuple[int, int]:
    """(element id, class code) of a LiDAR return's prim: the prim, or the nearest prim above it, in
    manifests["path_value"] (the union of the base and draw manifests' path values: an element's id + 1, a part's host
    id + 1, a page prop's and a site item's id + 1, the ground 0) gives the id as its value - 1, and its class label
    (manifests["classes"], read from the stage) the code of labels.CODE. ValueError for a path with no known prim and
    for a known prim without a class of labels.CODE."""
    import labels
    values, classes = manifests["path_value"], manifests["classes"]
    path = str(prim_path)
    while path and path not in values:
        cut = path.rfind("/")
        path = path[:cut] if cut > 0 else ""
    if not path:
        raise ValueError(f"{prim_path!r} is no prim of the draw's path values")
    name = classes.get(path)
    if name not in labels.CODE:
        raise ValueError(f"{path} carries no class label of labels.CODE ({name!r})")
    return int(values[path]) - 1, int(labels.CODE[name])


def no_prim_share(sweep: dict) -> float:
    """The share of a sweep's hits whose object id has no prim in the StableIdMap (prim ''), 0 without hits."""
    hit = np.asarray(sweep["hit"], bool)
    prims = np.asarray(sweep["prim"]).astype(str)
    n = int(hit.sum())
    return float(np.count_nonzero(hit & (prims == ""))) / n if n else 0.0


def return_arrays(sweep: dict, manifests: dict) -> dict:
    """lidar_model.RETURN_ARRAYS of a placed sweep in beam order (channel, then column, ascending): points in the
    sensor frame (float32, NaN for a miss), ranges (NaN for a miss), channel, column, time_offset_s, |cos incidence|,
    element and cls from element_of (a miss: element -1 and the sky's class; a hit without a prim: element -1 and
    NO_PRIM_CLASS) and hit. ValueError when the returns do not map one to one onto the beams or a prim is unknown."""
    import labels
    ch, col = np.asarray(sweep["channel"], np.int64), np.asarray(sweep["column"], np.int64)
    order = np.lexsort((col, ch))
    ch_o, col_o = ch[order], col[order]
    if len(order) and (ch_o.min() < 0 or col_o.min() < 0 or np.any((np.diff(ch_o) == 0) & (np.diff(col_o) == 0))):
        raise ValueError("the returns do not map one to one onto the beams")
    pts = np.column_stack([sweep["x"], sweep["y"], sweep["z"]]).astype(np.float32)[order]
    hit = np.asarray(sweep["hit"], bool)[order]
    pts[~hit] = np.nan
    r = np.linalg.norm(pts.astype(np.float64), axis=1)
    normal = np.asarray(sweep["normal"], np.float64).reshape(-1, 3)[order]
    with np.errstate(invalid="ignore", divide="ignore"):
        cosi = np.abs(np.sum(normal * pts.astype(np.float64), axis=1)) / np.where(r > 0, r, np.nan)
    prims = np.asarray(sweep["prim"]).astype(str)[order]
    element = np.full(len(order), -1, np.int64)
    cls = np.full(len(order), labels.SKY, np.int32)
    for path in np.unique(prims[hit]):
        rows = hit & (prims == path)
        if path == "":
            cls[rows] = NO_PRIM_CLASS
            continue
        element[rows], cls[rows] = element_of(str(path), manifests)
    return {"points": pts, "ranges": np.where(hit, r, np.nan), "channel": ch_o.astype(np.int32),
            "column": col_o.astype(np.int32),
            "time_offset_s": np.asarray(sweep["time_offset_ns"], np.float64)[order] / 1e9,
            "cos_incidence": cosi, "element": element, "cls": cls, "hit": hit}


def check_sweep(name: str, i: int, sweep: dict, table: dict, manifests: dict) -> tuple[dict, dict]:
    """(RETURN_ARRAYS, stats) of a placed sweep i of the LiDAR name that may be stored: it maps one to one onto table's
    beams (probe_lidar.check_beams), at most NO_PRIM_SHARE of its hits lack a prim and every hit's prim is known
    (return_arrays); else isaac_app.Refusal keyed by the sweep in words ("the VLP-16's sweep 3"). stats: index,
    timestamp_ns, returns, hits, no_prim_share, id_map_size, placement, max_az_err_deg, max_el_err_deg,
    tick_labels_off and scan."""
    import probe_lidar
    key = f"{SENSOR_WORDS.get(name, name)}'s sweep {i}"
    check = probe_lidar.check_beams(sweep, table)
    if not check["ok"]:
        raise isaac_app.Refusal(f"the sweep does not map one to one onto its beams: {check['numbers']}", key)
    share = no_prim_share(sweep)
    if share > NO_PRIM_SHARE:
        raise isaac_app.Refusal(f"{share:.4%} of its hits have no prim in the StableIdMap, more than "
                                f"{NO_PRIM_SHARE:.1%}", key)
    try:
        arrays = return_arrays(sweep, manifests)
    except ValueError as error:
        raise isaac_app.Refusal(str(error), key) from None
    n = check["numbers"]
    stats = {"index": i, "timestamp_ns": int(sweep["timestamp_ns"]), "returns": n["returns"],
             "hits": int(np.count_nonzero(arrays["hit"])), "no_prim_share": share,
             "id_map_size": sweep.get("id_map_size"), "placement": n["placement"],
             "max_az_err_deg": n["max_az_err_deg"], "max_el_err_deg": n["max_el_err_deg"],
             "tick_labels_off": n["tick_labels_off"], "scan": sweep.get("scan")}
    return arrays, stats


def probe_decisions() -> dict:
    """The pinned probe record (pre-flight M23): {"path", "sha256", "decisions", "step_hz", "kit_args"} of
    m4_folder('checks')/PROBE_RECORD. SystemExit when its sha256 is not PROBE_SHA256, when it does not decide the
    motion (frame_pose or bvh) and the ids (gmo), or when a check of it failed."""
    path = os.path.join(m4_paths.m4_folder("checks"), PROBE_RECORD)
    data = paths.read_bytes(path)
    if paths.sha256(data) != PROBE_SHA256:
        raise SystemExit(f"{paths.shown(path)} has the sha256 {paths.sha256(data)}, not the pinned {PROBE_SHA256}")
    record = paths.decode_json(data, path)
    decisions = record.get("decisions") or {}
    if decisions.get("motion") not in ("frame_pose", "bvh") or decisions.get("ids") != "gmo":
        raise SystemExit(f"{paths.shown(path)} decides {decisions!r}, which the tour runs do not follow")
    failed = sorted(name for name, check in (record.get("checks") or {}).items() if not check.get("ok"))
    if failed:
        raise SystemExit(f"{paths.shown(path)} records failed checks: {', '.join(failed)}")
    settings = record.get("settings") or {}
    return {"path": path, "sha256": PROBE_SHA256, "decisions": dict(decisions), "step_hz": settings.get("step_hz"),
            "kit_args": list(settings.get("kit_args") or [])}


def run_loop_args(step_hz) -> list:
    """The Kit arguments under which each render frame advances 1/step_hz s (probe run 13)."""
    return ["--/app/runLoops/main/rateLimitEnabled=true", f"--/app/runLoops/main/rateLimitFrequency={int(step_hz)}",
            "--/app/player/useFixedTimeStepping=true"]


def tour_words(meta: dict) -> str:
    """The tour in words for LOG.md: "the robot's device tour"."""
    return f"the {meta['vehicle']}'s {meta['kind']} tour"


def run_words(prep: dict) -> str:
    """The start of a run's LOG.md line, the tour in words: "The tour run of the robot's device tour on the check draw
    of <dataset> (flat pass, mode moving, limit 10, full variant)"."""
    plan = prep["plan"]
    return (f"The tour run of {tour_words(prep['meta'])} on the check draw of {prep['meta']['dataset']} "
            f"({plan['pass']} pass, mode {plan['mode']}" + (f", limit {plan['limit']}" if plan["limit"] else "")
            + f", {prep['args']['variant']} variant)")


def sweep_words(counts: dict) -> str:
    """The sweeps per LiDAR in words for LOG.md: "225 sweeps of the LMS111 and 90 sweeps of the VLP-16"; "" when
    none."""
    items = [f"{count} sweeps of {SENSOR_WORDS.get(name, name)}" for name, count in counts.items()]
    return paths.joined(items) if items else ""


REFUSAL_WORDS = (("does not map one to one", "a LiDAR sweep did not map one to one onto its beams"),
                 ("hits have no prim", "more than 0.1 % of a LiDAR sweep's hits had no prim"),
                 ("no prim of the draw", "a LiDAR return hit a prim outside the draw's labelled prims"),
                 ("carries no class label", "a LiDAR return hit a prim outside the draw's labelled prims"),
                 ("did not arrive before the captures", "planned sweeps did not arrive before a camera capture"),
                 ("never arrived", "planned sweeps did not arrive after the last planned frame"),
                 ("arrived twice", "a LiDAR sweep arrived twice"),
                 ("not at a sweep's start", "a LiDAR sweep began away from the tour's sweep times"),
                 ("the timeline", "the timeline's time left the planned render steps"),
                 ("world transform", "a sensor's pose was not reached"),
                 ("two captures differ", "the two captures of a camera sample differed"),
                 ("D455: ", "the two captures of a D455 sample differed"),
                 (render_frames.STALE, "a camera frame equalled the previous one"),
                 (D455_STALE, "a camera frame equalled the previous one"),
                 (render_frames.STALE_RGB, "a camera frame equalled the previous one"),
                 ("read-back", "the stage's read-back differed from its manifest"))


def stop_words(prep: dict, error: BaseException, written: dict, seconds: float) -> str:
    """A refused or failed run's LOG.md line in words: the tour, the cause (REFUSAL_WORDS; "a check refused the run"
    for another refusal, "an error stopped the run" for any other exception), the seconds and what was written
    (written: {samples, d455, sweeps: {sensor: count}}); the STOP line in the run's log keeps the details."""
    if isinstance(error, isaac_app.Refusal):
        cause = next((words for mark, words in REFUSAL_WORDS if mark in error.reason), "a check refused the run")
    else:
        cause = "an error stopped the run"
    items = [f"{written.get('samples', 0)} camera frames"]
    if written.get("d455"):
        items.append(f"{written['d455']} D455 frames")
    items += [f"{count} sweeps of {SENSOR_WORDS.get(name, name)}"
              for name, count in (written.get("sweeps") or {}).items()]
    return (f"{run_words(prep)} stopped after {seconds} s because {cause}, having written {paths.joined(items)} "
            "(the STOP line of the run's log gives the details).")


def _label_files(result: dict, record: dict, pass_: str) -> dict:
    """The files of a camera frame of the flat or the tie pass (PASS_FILES[pass_]): labels.npz (sem and inst uint32,
    depth float32), labels.json (the semantic and instance idToLabels) and the pass's json (record) last; ValueError for
    the colour pass."""
    if pass_ not in LABEL_PASSES:
        raise ValueError(f"the {pass_} pass does not write label files")
    kept = result["kept"]
    data = (paths.npz_bytes(sem=kept["sem"][0], inst=kept["inst"][0], depth=kept["depth"]),
            paths.json_bytes({"semantic": kept["sem"][1], "instance": kept["inst"][1]}), paths.json_bytes(record))
    return dict(zip(PASS_FILES[pass_], data))


# ---------------------------------------------------------------------------------------------- before the session

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line (module docstring): --tour, --variant (paths.VARIANTS), --pass (PASSES), --mode (MODES) and
    --limit N; argparse's SystemExit for anything else."""
    ap = argparse.ArgumentParser(description="A stored tour's camera samples, LiDAR sweeps and D455 frames in Isaac "
                                             "Sim (M4 Task 18).")
    ap.add_argument("--tour", required=True)
    ap.add_argument("--variant", required=True, choices=paths.VARIANTS)
    ap.add_argument("--pass", dest="pass_", required=True, choices=PASSES)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args(argv)


def prepare(args: argparse.Namespace) -> dict:
    """Every check that needs no Isaac (module docstring), in order; returns what the session needs."""
    try:
        content = traj_read.read(args.tour)
    except (ValueError, OSError) as error:
        raise SystemExit(f"the tour {args.tour!r} cannot be read: {error}") from None
    meta = content["meta"]
    check_variant(meta, args.variant)
    try:
        plan = plan_run(content, args.pass_, args.mode, args.limit)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    folder = run_folder(args.variant, args.tour, args.pass_, args.mode)
    check_new(folder)
    probe = probe_decisions()
    rgb = render_frames.rgb_choice() if args.pass_ == "colour" else None
    frames, frames_sha = render_frames.load_frames(meta["dataset"])
    every = dict(render_frames.group_by_draw(frames["frames"]))
    if meta["draw"] not in every:
        raise SystemExit(f"frames.json of {meta['dataset']} holds no record of the tour's draw")
    stage = render_frames.load_stage(meta["dataset"], meta["draw"], plan["flavour"], every[meta["draw"]], {},
                                     args.variant)
    isaac = render_frames.isaac_release()
    code = paths.code_hashes(*CODE_FILES)
    poses = frame_poses(plan, content)
    extra = isaac_app.kit_args() + (run_loop_args(plan["step_hz"]) if plan["frames"] else [])
    stem = os.path.join(m4_paths.m4_folder("trajectories"), args.tour)
    tour_files = {name: paths.sha256(paths.read_bytes(stem + name)) for name in (".json", ".npz")}
    return {"args": vars(args), "content": content, "meta": meta, "plan": plan, "folder": folder, "probe": probe,
            "rgb": rgb, "frames_json_sha256": frames_sha, "stage": stage, "isaac": isaac, "code": code,
            "poses": poses, "config": isaac_app.launch_config(extra_args=extra), "tour_files": tour_files,
            "written": {"samples": 0, "d455": 0, "sweeps": {}}}


# --------------------------------------------------------------------------------------------- inside Isaac Sim

class Engine:
    """The engine's side of a run inside Isaac Sim: the open stage, the vehicle camera and its products, the D455, the
    LiDARs and the timeline, with the methods that drive() and take_sample() call."""

    def __init__(self, app, prep: dict):
        self.app, self.prep, self.plan = app, prep, prep["plan"]
        self.colour = self.plan["pass"] == "colour"
        self.opened, self.d455, self.lidars, self.seen = {}, None, {}, {}
        self.timeline, self.frame_times, self.settings = None, [], {}

    # -- opening
    def setup(self) -> dict:
        """The stage (render_frames.open_draw), its read-back, the rgb product in the colour pass, the D455 and the
        LiDARs in the flat and tie passes, and the timeline when the plan has frames; returns the read-back."""
        stage, first = self.prep["stage"], sample_record(self.plan["samples"][0])
        self.opened = render_frames.open_draw(self.app, stage["path"], stage["scene_id"], first, {})
        found = render_frames.read_back(self.opened["stage"], stage["expect"])
        difference = render_frames.read_back_difference(found, stage["expect"])
        if difference is not None:
            raise isaac_app.Refusal(difference, first["key"])
        if self.colour:
            render_frames.attach_rgb(self.opened, self.prep["rgb"], first)
        if self.plan["d455"] or self.plan["frames"]:
            self._tour_scope()
        if self.plan["d455"]:
            self._make_d455()
        if self.plan["frames"]:
            self._make_lidars()
            self._timeline()
        return found

    def _session(self):
        from pxr import Usd
        stage = self.opened["stage"]
        return Usd.EditContext(stage, Usd.EditTarget(stage.GetSessionLayer()))

    def _tour_scope(self) -> None:
        """TOUR_PATH as an Xform with no transform in the session layer, the parent of the D455 and the LiDARs."""
        from pxr import UsdGeom
        with self._session():
            UsdGeom.Xform.Define(self.opened["stage"], TOUR_PATH)

    def _make_d455(self) -> None:
        from pxr import Gf, UsdGeom
        import depth_cam
        k = depth_cam.intrinsics(profiles.SENSORS["d455"])
        with self._session():
            cam = UsdGeom.Camera.Define(self.opened["stage"], D455_PATH)
            for name, value in camera.usd_lens(k).items():
                cam.GetPrim().GetAttribute(name).Set(Gf.Vec2f(*value) if name == "clippingRange" else value)
            render_frames.pose_camera(cam, sample_record(self.plan["d455"][0]))
        product, annotators = isaac_app.attach_annotators(D455_PATH, (int(k["width"]), int(k["height"])))
        self.d455 = {"camera": cam, "product": product, "annotators": annotators, "intrinsics": k}
        for _ in range(render_frames.WARM_UP_CAPTURES):
            isaac_app.capture(annotators)

    def _make_lidars(self) -> None:
        from isaacsim.sensors.experimental.rtx import LidarSensor, Lidar
        from pxr import Sdf, UsdGeom, Vt
        import encode
        import lidar_model
        import probe_lidar
        import scene_usd
        stage = self.opened["stage"]
        draw = encode.load_draw(self.prep["meta"]["dataset"], self.prep["meta"]["draw"], self.prep["args"]["variant"])
        classes = {}
        for path in draw["path_value"]:
            prim = stage.GetPrimAtPath(path)
            names = scene_usd.class_label(prim) if prim.IsValid() else []
            classes[path] = names[0] if len(names) == 1 else None
        self.manifests = {"path_value": draw["path_value"], "classes": classes}
        self.settings["classes_missing"] = sum(1 for v in classes.values() if v is None)
        with self._session():
            for name in sorted(self.plan["sweeps"]):
                prof = lidar_model.load(name)
                attrs = lidar_model.omni_attributes(prof)
                pose = self.prep["poses"][name]["pose"][0]
                lid = Lidar(f"{TOUR_PATH}/Lidar_{name}", attributes={k: v for k, v in attrs.items()
                                                                     if not isinstance(v, list)},
                            aux_output_level="FULL", positions=[pose[:3].tolist()], orientations=[pose[3:].tolist()])
                prim = lid.prims[0]
                probe_lidar._set_arrays(prim, {k: v for k, v in attrs.items() if isinstance(v, list)}, Sdf, Vt)
                ops = {op.GetOpType(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
                if UsdGeom.XformOp.TypeTranslate not in ops or UsdGeom.XformOp.TypeOrient not in ops:
                    raise isaac_app.Refusal(f"the LiDAR {name}'s prim has no translate and orient ops", f"lidar {name}")
                sensor = LidarSensor(lid, annotators=["generic-model-output", "stable-id-map"])
                self.lidars[name] = {"prim": prim, "sensor": sensor, "prof": prof,
                                     "table": lidar_model.beam_table(prof),
                                     "translate": ops[UsdGeom.XformOp.TypeTranslate],
                                     "orient": ops[UsdGeom.XformOp.TypeOrient],
                                     "in_session": bool(stage.GetSessionLayer().GetPrimAtPath(prim.GetPath()))}
                self.seen[name] = set()
        for name in self.lidars:
            self._set_pose(name, self.prep["poses"][name]["pose"][0])
        self.settings["lidar_prims_in_session_layer"] = {n: v["in_session"] for n, v in self.lidars.items()}

    def _timeline(self) -> None:
        import omni.timeline
        step = float(self.plan["step_hz"])
        with self._session():
            self.opened["stage"].SetTimeCodesPerSecond(step)
            self.opened["stage"].SetFramesPerSecond(step)
        timeline = omni.timeline.get_timeline_interface()
        timeline.set_end_time(1e6)
        timeline.set_time_codes_per_second(step)
        timeline.set_target_framerate(step)
        timeline.set_current_time(0.0)
        self.timeline = timeline
        try:
            import carb
            self.settings["raytracing_motion_enabled"] = carb.settings.get_settings().get(
                "/renderer/raytracingMotion/enabled")
        except Exception as error:                      # a reading only
            self.settings["raytracing_motion_enabled"] = f"{type(error).__name__}: {error}"

    def _set_pose(self, name: str, pose) -> None:
        """The LiDAR's translate and orient ops set to pose (x, y, z, qw, qx, qy, qz) in the session layer, and its
        world transform checked against it."""
        from pxr import Gf, Usd, UsdGeom
        lid = self.lidars[name]
        x, y, z, w, i, j, k = (float(v) for v in pose)
        double = lid["orient"].GetPrecision() == UsdGeom.XformOp.PrecisionDouble
        with self._session():
            lid["translate"].Set(Gf.Vec3d(x, y, z) if lid["translate"].GetPrecision()
                                 == UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f(x, y, z))
            lid["orient"].Set(Gf.Quatd(w, i, j, k) if double else Gf.Quatf(w, i, j, k))
        world = np.array(UsdGeom.Xformable(lid["prim"]).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
                         np.float64)
        want = np.eye(4)
        want[:3, :3] = _rotation((w, i, j, k)).T              # USD's row-vector form
        want[3, :3] = (x, y, z)
        error = float(np.max(np.abs(world - want)))
        if not error <= (1e-9 if double else 1e-5):
            raise isaac_app.Refusal(f"the LiDAR {name}'s world transform differs from its pose by {error!r}",
                                    f"lidar {name}")

    # -- the methods that drive() and take_sample() call
    def pose(self, record: dict, d455: dict | None) -> None:
        """The vehicle camera posed at record and, given d455 (the D455's own sample record), the D455 in the session
        layer, each through render_frames.pose_camera (a Refusal when a pose is not reached)."""
        render_frames.pose_camera(self.opened["camera"], record)
        if d455 is not None:
            with self._session():
                render_frames.pose_camera(self.d455["camera"], d455)

    def _with_d455(self, cap: dict) -> dict:
        if self.d455 is not None:
            cap["d455"] = isaac_app._label_arrays(self.d455["annotators"])     # the same renderer step
        return cap

    def settle(self) -> dict:
        """One settle capture: both products in the colour pass, the label product (and the D455's annotators after
        the same step) in the flat and tie passes."""
        if self.colour:
            return render_frames.capture_both(self.opened, self.prep["rgb"])
        return self._with_d455(isaac_app.capture(self.opened["annotators"]))

    def checked(self, key: str) -> tuple[dict, dict]:
        """One checked capture (render_frames.checked_capture, the settings read back right before it, the D455
        product's too) and its readings; the D455's arrays come from the same renderer step."""
        before = None if self.d455 is None else render_frames.checked_settings(self.d455["product"], key)
        # render_frames' pass names the products: both in the colour pass, the label product alone in the flat and
        # tie passes (the tie pass on the inset stage)
        cap, readings = render_frames.checked_capture(self.opened, self.prep["rgb"], key,
                                                      "inset" if self.colour else "flat")
        if before is not None:
            readings["d455_before_capture"] = before
        return self._with_d455(cap), readings

    def frame(self, f: int, poses: dict | None) -> None:
        """Render frame f: each LiDAR posed at poses (None holds the poses), the timeline played, one app.update(),
        and the timeline's time recorded; after the run's first frame the timeline's time codes per second, which
        its setters apply only then, go into the run's settings. A Refusal when the time is not (f + 1) / step."""
        if poses is not None:
            for name, pose in poses.items():
                self._set_pose(name, pose)
        if not self.timeline.is_playing():
            self.timeline.play()
        self.app.update()
        now = float(self.timeline.get_current_time())
        if not self.frame_times:
            self.settings["time_codes_per_second"] = float(self.timeline.get_time_codes_per_second())
        self.frame_times.append(now)
        want = (f + 1) / self.plan["step_hz"]
        if abs(now - want) > 1e-6:
            raise isaac_app.Refusal(f"the timeline reads {now!r} s after render frame {f}, not {want!r} s", "timeline")

    def received(self) -> list:
        """[(sensor, sweep)] of the LiDAR outputs that arrived since the last call: each new timestamp's generic
        model output copied (probe_lidar._gmo_arrays, with the StableIdMap read for that sweep), its columns from its
        times and cut to the sector, and its returns placed on the beam table (probe_lidar._placed); an output with
        no returns or a timestamp already taken is skipped."""
        from isaacsim.sensors.experimental.rtx import (parse_generic_model_output_data, parse_object_ids,
                                                       parse_stable_id_map_data)
        import probe_lidar
        out = []
        for name, lid in self.lidars.items():
            data, _ = lid["sensor"].get_data("generic-model-output")
            if data is None:
                continue
            gmo = parse_generic_model_output_data(data)
            stamp = int(gmo.timestampNs)
            if int(gmo.numElements) <= 0 or stamp in self.seen[name]:
                continue
            self.seen[name].add(stamp)
            raw, _ = lid["sensor"].get_data("stable-id-map")              # read for every sweep
            id_map = (parse_stable_id_map_data(raw.numpy() if hasattr(raw, "numpy") else raw)
                      if raw is not None else {})
            sweep = probe_lidar._placed(probe_lidar._gmo_arrays(gmo, id_map, parse_object_ids), lid["prof"],
                                        lid["table"])
            sweep["id_map_size"] = len(id_map)
            out.append((name, sweep))
        return out

    def hold(self) -> None:
        """One update with the timeline paused, which delivers the sweeps that have ended without a time step
        (diagnostic run 1); a Refusal when the timeline's time moved."""
        before = float(self.timeline.get_current_time())
        if self.timeline.is_playing():
            self.timeline.pause()
        self.app.update()
        now = float(self.timeline.get_current_time())
        if abs(now - before) > 1e-9:
            raise isaac_app.Refusal(f"the timeline moved from {before!r} s to {now!r} s in an update with it held",
                                    "timeline")

    def pause(self) -> None:
        """The timeline paused after the drain, before the samples after the window."""
        self.timeline.pause()


def run_tour(app, prep: dict, began: float) -> dict:
    """The run inside Isaac Sim (module docstring): opens the stage, drives the events, writes every file, run.json
    last, and one LOG.md line; returns the run record."""
    plan, folder, meta = prep["plan"], prep["folder"], prep["meta"]
    tools = render_frames.versions(prep["isaac"])
    engine = Engine(app, prep)
    paths.make_folder(folder)
    found = engine.setup()
    opened_s = isaac_app.seconds(began)
    stage = prep["stage"]
    sweep_stats = {name: [] for name in plan["sweeps"]}
    written = prep["written"]
    common = {"tour": plan["tour"], "variant": prep["args"]["variant"], "pass": plan["pass"], "mode": plan["mode"],
              "draw": stage["draw"], "frames_json_sha256": prep["frames_json_sha256"]}

    def on_sample(sample: dict, result: dict) -> None:
        kept, i = result["kept"], sample["index"]
        settings = {"launch": prep["config"], "after_reset": engine.opened["after_reset"], **result["readings"]}
        extra = {"index": i, "t": sample["t"], "capture_t": sample["capture_t"], **common}
        target = os.path.join(folder, "camera", str(i))
        if plan["pass"] == "colour":
            rgb = prep["rgb"]
            hdr_npy = paths.npy_bytes(kept["hdr"])
            fields = {"rgb_product": rgb, "products": engine.opened["products"], "hdr_sha256": paths.sha256(hdr_npy),
                      "hdr_repeat": result["hdr_repeat"]}
            meta_json = render_frames.meta_record(stage, result["record"], prep["isaac"], settings, fields,
                                                  result["settle"], prep["code"], tools, result["seconds"],
                                                  frames_json_sha256=prep["frames_json_sha256"],
                                                  variant=prep["args"]["variant"], read_back=found)
            render_frames.write_frame(target, render_frames.frame_files("inset", kept, {**meta_json, **extra},
                                                                        hdr_npy))
        else:
            record = {"key": result["record"]["key"], "pose": sample["pose"], **extra,
                      "usd_sha256": stage["usd_sha256"], "manifest_sha256": stage["manifest_sha256"],
                      "read_back": found, "settings": settings, "settle": result["settle"], "repeat_equal": True,
                      "code": prep["code"], "versions": tools, "seconds": result["seconds"]}
            render_frames.write_frame(target, _label_files(result, record, plan["pass"]))
        if "d455" in kept:
            d = next(x for x in plan["d455"] if x["index"] == i)
            data = paths.npz_bytes(depth=kept["d455"]["depth"], sem=kept["d455"]["sem"][0],
                                   inst=kept["d455"]["inst"][0])
            record = {"key": str(i), "t": d["t"], "pose": d["pose"], "intrinsics": engine.d455["intrinsics"],
                      "semantic": kept["d455"]["sem"][1], "instance": kept["d455"]["inst"][1],
                      "npz_sha256": paths.sha256(data), "repeat_equal": True,
                      "before_capture": result["readings"].get("d455_before_capture"), **extra}
            render_frames.write_frame(os.path.join(folder, "d455"), {f"{i}.npz": data,
                                                                    f"{i}.json": paths.json_bytes(record)})
            written["d455"] += 1
        written["samples"] += 1

    def on_sweep(name: str, i: int, sweep: dict) -> None:
        arrays, stats = check_sweep(name, i, sweep, engine.lidars[name]["table"], engine.manifests)
        data = paths.npz_bytes(**arrays)
        target = os.path.join(folder, "lidar", name)
        paths.make_folder(target)
        paths.write_new(os.path.join(target, f"{i}.npz"), data)
        sweep_stats[name].append(dict(stats, sha256=paths.sha256(data)))
        written["sweeps"][name] = written["sweeps"].get(name, 0) + 1

    out = drive(plan, engine, prep["poses"], on_sample, on_sweep)
    files = {}
    if plan["frames"]:
        frames = dict(out["frames"], timeline_t=np.array(engine.frame_times, np.float64))
        data = paths.npz_bytes(**frames)
        paths.write_new(os.path.join(folder, "frames.npz"), data)
        files["frames.npz"] = paths.sha256(data)
    now = paths.code_hashes(*CODE_FILES)
    record = {**common, "limit": plan["limit"], "flavour": plan["flavour"], "dataset": meta["dataset"],
              "step_hz": plan["step_hz"] if plan["frames"] else None,
              "placement": ({"hold": "held_pose"}.get(plan["mode"], prep["probe"]["decisions"]["motion"])
                            if plan["frames"] else None),
              "samples": out["samples"], "d455": len(plan["d455"]), "sweeps": out["sweeps"],
              "sweeps_planned": {n: len(r) for n, r in plan["sweeps"].items()}, "extra_sweeps": out["extra"],
              "frames": plan["frames"], "drain_frames": out["drain_frames"], "holds": out["holds"], "refusals": 0,
              "probe": {"record": prep["probe"]["path"], "sha256": prep["probe"]["sha256"],
                        "decisions": prep["probe"]["decisions"]},
              "motion_bvh": False, "launch": prep["config"], "settings": engine.settings,
              "stage": {"path": stage["path"], "usd_sha256": stage["usd_sha256"],
                        "manifest_sha256": stage["manifest_sha256"]}, "read_back": found,
              "trajectory": prep["tour_files"], "files": files, "sweep_stats": sweep_stats,
              "code": prep["code"], "code_changed": sorted(n for n in CODE_FILES if now.get(n) != prep["code"].get(n)),
              "versions": tools, "open_s": opened_s, "seconds": isaac_app.seconds(began)}
    paths.write_new(os.path.join(folder, "run.json"), paths.json_bytes(record, allow_nan=True))
    items = [f"{out['samples']} camera frames"] + ([f"{len(plan['d455'])} D455 frames"] if plan["d455"] else [])
    items += [sweep_words({name: count}) for name, count in out["sweeps"].items()]
    frames_text = (f" over {plan['frames']} render frames, with {out['drain_frames']} more after them until the last "
                   "sweeps arrived," if plan["frames"] else "")
    paths.log_line(f"{run_words(prep)} wrote {paths.joined(items)}{frames_text} to "
                   f"{m4_paths.m4_folder('tour_runs').replace(chr(92), '/')} in {record['seconds']} s with no "
                   "refusal.")
    isaac_app.say("RUN " + json.dumps({"samples": out["samples"], "sweeps": out["sweeps"],
                                       "drain_frames": out["drain_frames"], "seconds": record["seconds"]}))
    return record


def main(argv: list[str] | None = None) -> int:
    """The exit code: parse_args, sys.argv cut to the script's name, prepare(), then the session
    (isaac_app.run_session); a refusal or an error inside it is logged in LOG.md before its STOP line."""
    args = parse_args(argv)
    sys.argv = sys.argv[:1]
    prep = prepare(args)
    began = time.perf_counter()

    def run(app) -> None:
        """The session: run_tour, with a stopped run's LOG.md line (stop_words) before its STOP line."""
        isaac_app.say(f"STARTED after {isaac_app.seconds(began)} s")
        try:
            run_tour(app, prep, began)
        except Exception as error:
            paths.log_line(stop_words(prep, error, prep["written"], isaac_app.seconds(began)))
            raise

    return isaac_app.run_session(run, prep["config"])


if __name__ == "__main__":
    sys.exit(main())
