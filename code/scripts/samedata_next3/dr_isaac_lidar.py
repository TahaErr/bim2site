"""LiDAR check of the flown paths (route A, Task 6): a flown path of an Isaac storey-draw replayed as a hold-mode drone
tour with the browser profile's drone_3d LiDAR on the draw's M3 carryover stages, and the check of the RTX returns
against the clearance line and the Python slice grid.

Plan docs/superpowers/plans/2026-12-21-drone-isaac-test.md (Task 6); spec
docs/superpowers/specs/2026-12-21-drone-isaac-test-design.md (design 7 and the calls after the builder check); ledger
rulings in .superpowers/sdd/2026-12-21-drone-isaac-test/progress.md. Project environment, CPU only. scripts/isaac is
imported, never edited; the base dataset is read through dr_isaac (frame_ref only).

Operational steps (plan Task 6 step 5, GPU steps after gpu_check and the scratchpad GPU lock):
    python -B scripts/samedata/dr_isaac_lidar.py tour --episode <episode json> [--stem STEM] [--every 10]
    D:/isaac/env/python.exe -B scripts/isaac/replay.py --tour STEM --variant carryover --pass flat --mode hold
    D:/isaac/env/python.exe -B scripts/isaac/replay.py --tour STEM --variant carryover --pass tie --mode hold
    python -B scripts/isaac/sensor_out.py --run carryover/STEM/flat-hold
    python -B scripts/samedata/dr_isaac_lidar.py check --run carryover/STEM/flat-hold [--out NAME]
sensor_out.py refuses a flat run without the tie run of its tour and mode (sensor_out.tie_partner), so the tie pass
runs too. The CLI writes no LOG.md line.

Public API:
    SENSOR = "drone_3d", EVERY = 10, BAND_M = 0.3, CLEARANCE_M = 0.25, MAX_RANGE_M = 6.0, AGREE_TOL_M = 0.2,
    VARIANT = "carryover", OUT = work/out/samedata/drone/isaac/lidar_check
    write_path_tour(stem, path, draw, storey, every=10, source=None, dataset="gercekci-v2") -> str
        the tour's json path in m4_folder('trajectories'); trajectory.write's files <stem>.npz and <stem>.json, never
        overwritten (FileExistsError before anything is written).
    check(run_dir, s) -> dict
        {key, draw, storey, run, tour, sensor, every, samples, flight_z, band_m, clearance_line_m, max_range_m,
        min_clearance_m, poses_below_0_25, poses [{path_index, sweep, x, y, clearance_m, band_returns}], agreement,
        source, tour_files, run_json_sha256, out_json_sha256}; plain JSON types, None where nothing was seen.
    agreement(grid, sample_xy, points_xy, max_range=6.0) -> dict
        {rtx_cells, grid_cells, rtx_in_grid, grid_in_rtx, within_0_2_m {rtx_in_grid, grid_in_rtx}, max_range_m}.
    main(argv) -> int: the CLI above.

Rules (spec design 7 and the plan's Global Constraints):
- Samples: every 10th pose of the episode's path (indices 0, 10, 20 and so on; the path's last pose only when its
  index is a multiple of 10). The drone's centre is at the flight height floor_top + 1.5 m; the drone_3d LiDAR sits
  0.12 m below it (its browser mount).
- Ruling (plan Task 6): the device OS0-32 needs M3 full-variant stages, which exist for two draws only, so the tour
  uses the browser drone profile and its drone_3d LiDAR on the carryover stages; write_path_tour refuses a draw
  without M3 carryover stages (dr_isaac.require_stages, the draw named) before anything is written.
- check keeps, from each sample's sweep, the returns within +-0.3 m of the flight height (|z - (floor_top + 1.5)|
  <= 0.3). A sample's clearance is the plan distance from the drone's centre to its nearest band return; a pose
  below the 0.25 m clearance line is counted and reported as a finding, not scored as a failure (spec, calls after
  the builder check). A sample with no band return has clearance None and is not below the line.
- Agreement (plan Task 6): over the cells of the slice grid (dr_isaac's true grid, robot.OccupancyGrid's occ, the
  prisms without the robot radius; the outside of the outline is occupied, the planar sensor's rule), rtx_in_grid is
  the share of the cells holding a band return within 6 m of its sample that the grid marks occupied, and
  grid_in_rtx the reverse: the share of the grid's occupied cells within 6 m of a sample that hold a band return.

Builder choices (each in the task-6 report):
- Tour timing: legs go straight from sample to sample and each lasts one sweep period (0.1 s), the last leg a hover
  of two periods at the last sample, so sweep j starts at the arrival at sample j and replay.py's hold mode casts
  the whole of it from the sample (frame_poses keeps each sweep's first stored row). The legs are not flown within
  the profile's limits; the tour is a carrier of held sweeps, and only the sweeps at the samples are used. A tour at
  the profile's speed would hold the same samples with about 30 unused sweeps between two of them (about 3 s a
  leg), 30 times the render frames and disk. The json says so (path_check.timing). Yaw 0 and gimbal pitch 0 on
  every leg, h None as in the drone tours.
- Camera samples (replay.py captures one per sample in the flat pass): only the arrivals, each a copy of its goal's
  pose (the samples and the tail's end); camera_hz = 1 / (the tour's length + 1 s) leaves one regular time, 0,
  which the first arrival replaces. Sample positions are rounded to 1 um. Both keep replay.py's stale rule (a
  camera sample whose depth equals the previous one byte for byte while the two poses differ is refused,
  render_frames.is_stale) from refusing a path that comes back to a pose within float error, or a hover pose
  evaluated from its polynomial.
- The tour's meta holds path_check {sensor, every, path_poses, path_index, samples, sweeps, storey, floor_top,
  flight_z, band_m, clearance_line_m, timing, builder, source}; sweeps are taken from the goals' arrival times, and
  the stored first row of each sample's sweep is checked against the sample before the files are written. The
  noise seed of sensor_out.py is the tour seed, dr_isaac.SEED (0).
- check reads sensor_out.py's out/lidar/drone_3d/<i>.npz (points_scene and hit, with its noise and drop-out) and
  refuses (ValueError) a run that is not a carryover flat-hold run placed with held poses, a run made from other
  tour files than the present ones, outputs whose out.json is missing or names another run.json, a storey-draw other
  than the tour's, a sample sweep that was not stored, and a sample sweep whose frames in frames.npz were not held at
  the sample (within 1e-6 m).
- grid_in_rtx counts only the grid's surface cells (occupied cells with a free 4-neighbour): a horizontal sensor
  never sees the inside of a prism or the solid outside of the outline, of which only the edge next to free cells
  remains. within_0_2_m gives both shares again with 0.2 m of slack between cell centres (AGREE_TOL_M, Task 2's
  SCAN_TOL_M), since a face on a cell edge or 2 cm of range noise moves a return into the next cell.
- CLI: `tour` names the tour lidar_<run folder>_<episode file stem> unless --stem is given and records the episode
  (path relative to the project, sha256, policy, key, deterministic, sample_seed) as path_check.source; `check`
  writes OUT/<tour>.json (or --out NAME) once, opened with "xb". The episode is either run_episode's dict or Task 3's
  episode file, whose identity stays at the top level and whose "result" holds run_episode's dict and so the path;
  a result whose draw, storey or key differs from the identity is refused.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dr_isaac as I  # noqa: E402  (puts scripts/isaac and scripts/cmp728 on sys.path)
import dr_world as W  # noqa: E402

import collision  # noqa: E402  (scripts/isaac, imported read-only)
import drone_tour as D  # noqa: E402
import m4_paths  # noqa: E402
import paths  # noqa: E402
import profiles  # noqa: E402
import traj_read  # noqa: E402
import trajectory  # noqa: E402

SENSOR = "drone_3d"
VEHICLE, KIND = "drone", "browser"
EVERY = 10
BAND_M = 0.3
CLEARANCE_M = 0.25
MAX_RANGE_M = float(W.MAX_RANGE)
AGREE_TOL_M = float(I.SCAN_TOL_M)
TAIL_SWEEPS = 2
XY_DECIMALS = 6                    # sample positions rounded to 1 um (replay.py's stale rule, module docstring)
TOUR_SEED = int(I.SEED)
VARIANT, PASS, MODE, PLACEMENT = "carryover", "flat", "hold", "held_pose"
POSE_TOL_M = 1e-6
OUT = os.path.join(I.REPO, "work", "out", "samedata", "drone", "isaac", "lidar_check")
TIMING = ("each leg lasts one sweep period and the last is a hover of two, so every sample is held for one whole "
          "sweep; the legs are not flown within the profile's limits, and only the held sweeps at the samples are "
          "used")
SELF = "scripts/samedata/dr_isaac_lidar.py"


# ------------------------------------------------------------------------------------------------ helpers
def _own_sha16() -> str:
    with open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def _whole(value, what: str, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < low:
        raise ValueError(f"{what} must be a whole number of at least {low}, got {value!r}")
    return int(value)


def _plan_path(path) -> np.ndarray:
    try:
        P = np.asarray(path, float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"the path must be a list of [x, y] poses ({e})") from None
    if P.ndim != 2 or P.shape[1] != 2 or len(P) == 0 or not np.all(np.isfinite(P)):
        raise ValueError(f"the path must be a non-empty list of finite [x, y] poses, got an array of shape {P.shape}")
    return P


def _inputs() -> dict:
    """The sha256 of the scene package's inputs, as tour_build records them."""
    return {name: paths.sha256(paths.read_bytes(os.path.join(I.PACKAGE, name))) for name in ("scene.json",
                                                                                           "geometry.bin")}


def _pose(xyz) -> dict:
    x, y, z = (float(v) for v in xyz)
    return {"x": x, "y": y, "z": z, "h": None, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}


def _read(path: str) -> bytes:
    """The bytes of path through the read guard; ValueError naming the file when it cannot be read."""
    try:
        return paths.read_bytes(path)
    except OSError as e:
        raise ValueError(f"{paths.posix(path)} cannot be read ({e})") from None


def _tour_files(tour: str) -> dict:
    """{'.json', '.npz': sha256} of the tour's present files, as replay.py records them in run.json's trajectory."""
    stem = os.path.join(m4_paths.m4_folder("trajectories"), tour)
    return {ext: paths.sha256(_read(stem + ext)) for ext in (".json", ".npz")}


def _check_held(content: dict, pc: dict) -> None:
    """ValueError unless every sample's sweep is stored and its first row (the pose hold mode keeps) is the sample's
    LiDAR position: the sample at the flight height plus the mount (yaw 0, level body)."""
    sweeps = traj_read.sweep_poses(content, SENSOR)
    mount = [float(v) for v in content["meta"]["lidars"][SENSOR]["mount"]]
    for k, (x, y), sw in zip(pc["path_index"], pc["samples"], pc["sweeps"]):
        if sw >= len(sweeps):
            raise ValueError(f"the sweep {sw} of path pose {k} is not stored ({len(sweeps)} sweeps)")
        want = np.array([x + mount[0], y + mount[1], pc["flight_z"] + mount[2]])
        if np.abs(sweeps[sw]["poses"][0, 1:4] - want).max() > POSE_TOL_M:
            raise ValueError(f"the sweep {sw} does not start at path pose {k}")


# ------------------------------------------------------------------------------------------------ the tour
def write_path_tour(stem, path, draw, storey, every: int = EVERY, source=None, dataset: str = I.DATASET) -> str:
    """The hold-mode drone tour of a flown path (module docstring), written to m4_folder('trajectories') as
    <stem>.npz and <stem>.json; returns the json path. ValueError for a stem that is not plain, every below 1, a path
    that is not a non-empty list of finite [x, y], a draw without M3 carryover stages (named) or not in the dataset
    and a storey outside the scene; FileExistsError when either file exists."""
    if not paths.is_plain(stem):
        raise ValueError(f"{stem!r} is not a plain tour name")
    every = _whole(every, "every", 1)
    P = _plan_path(path)
    I.require_stages(draw, carryover=True, dataset=dataset)
    recs = I.draw_records(dataset)
    if draw not in recs:
        raise ValueError(f"{dataset} has no draw {draw}")
    scene_draw = copy.deepcopy(recs[draw])
    world = collision.build_world(I.PACKAGE, scene_draw, KIND)
    storey = _whole(storey, "storey", 0)
    if storey >= len(world.storeys):
        raise ValueError(f"storey must be an index 0 to {len(world.storeys) - 1}, got {storey}")
    floor_top = float(world.floor_top(storey))
    z = floor_top + I.FLIGHT_H_M
    prof = profiles.profile(VEHICLE, KIND)
    rate = float(prof["lidar_rigs"][SENSOR]["rate_hz"])
    period = 1.0 / rate
    index = list(range(0, len(P), every))
    goals = [(round(float(P[k, 0]), XY_DECIMALS), round(float(P[k, 1]), XY_DECIMALS), z) for k in index]
    legs = [D.min_snap_leg([a, b], 0.0, 0.0, [period]) for a, b in zip(goals, goals[1:])]
    legs.append(D.min_snap_leg([goals[-1], goals[-1]], 0.0, 0.0, [TAIL_SWEEPS * period]))
    flights = D.split_flights([leg.duration for leg in legs], prof["flight_time_s"])
    camera_hz = 1.0 / (period * (len(goals) - 1 + TAIL_SWEEPS) + 1.0)     # one regular time, 0: the first arrival
    pc = {"sensor": SENSOR, "every": every, "path_poses": int(len(P)), "path_index": index,
          "samples": [[g[0], g[1]] for g in goals], "sweeps": [], "storey": storey, "floor_top": floor_top,
          "flight_z": z, "band_m": BAND_M, "clearance_line_m": CLEARANCE_M, "timing": TIMING,
          "builder": {"file": SELF, "sha16": _own_sha16()}, "source": source}
    meta = {"tour": stem, "seed": TOUR_SEED, "dataset": dataset, "draw": draw, "inputs": _inputs(),
            "scene_draw": scene_draw, "goals": [{"pose": _pose(g)} for g in goals + [goals[-1]]], "path_check": pc}
    content = trajectory.from_drone(legs, [(0.0, 0.0)] * len(legs), flights, prof, meta, world,
                                    {"camera_hz": camera_hz, "lidar_window_s": None})
    for g in content["meta"]["goals"][:len(goals)]:
        f = float(g["arrival_t"]) * rate
        if abs(f - round(f)) > 1e-6:
            raise ValueError(f"a sample is reached at {g['arrival_t']} s, between two sweep starts")
        pc["sweeps"].append(int(round(f)))
    _check_held(content, content["meta"]["path_check"])
    return trajectory.write(stem, content)[1]


# ------------------------------------------------------------------------------------------------ the check
def agreement(grid, sample_xy, points_xy, max_range: float = MAX_RANGE_M) -> dict:
    """The agreement of band returns (points_xy, plan positions within max_range of their sample) with the slice grid
    (module docstring): counts and shares, None for a share without cells."""
    from scipy.ndimage import distance_transform_edt
    occ = np.asarray(grid.occ, bool)
    res = float(grid.res)
    rows, cols = occ.shape
    pts = np.asarray(points_xy, float).reshape(-1, 2)
    seen = np.zeros(occ.shape, bool)
    if len(pts):
        rc = grid.world_to_cell(pts)
        ok = (rc[:, 0] >= 0) & (rc[:, 0] < rows) & (rc[:, 1] >= 0) & (rc[:, 1] < cols)
        seen[rc[ok, 0], rc[ok, 1]] = True
    xs = grid.origin[0] + (np.arange(cols) + 0.5) * res
    ys = grid.origin[1] + (np.arange(rows) + 0.5) * res
    near = np.zeros(occ.shape, bool)
    reach = float(max_range) + 1e-9
    for x, y in np.asarray(sample_xy, float).reshape(-1, 2):
        c0, c1 = np.searchsorted(xs, x - reach), np.searchsorted(xs, x + reach, side="right")
        r0, r1 = np.searchsorted(ys, y - reach), np.searchsorted(ys, y + reach, side="right")
        near[r0:r1, c0:c1] |= (xs[None, c0:c1] - x) ** 2 + (ys[r0:r1, None] - y) ** 2 <= reach ** 2
    pad = np.pad(occ, 1, constant_values=True)
    open_side = ~pad[:-2, 1:-1] | ~pad[2:, 1:-1] | ~pad[1:-1, :-2] | ~pad[1:-1, 2:]
    surface = occ & open_side & near
    n_seen, n_surf = int(seen.sum()), int(surface.sum())
    to_occ = distance_transform_edt(~occ) * res if occ.any() else np.full(occ.shape, np.inf)
    to_seen = distance_transform_edt(~seen) * res if n_seen else np.full(occ.shape, np.inf)
    close = AGREE_TOL_M + 1e-9

    def share(count, total):
        return float(count) / total if total else None

    return {"rtx_cells": n_seen, "grid_cells": n_surf,
            "rtx_in_grid": share(np.count_nonzero(seen & occ), n_seen),
            "grid_in_rtx": share(np.count_nonzero(surface & seen), n_surf),
            "within_0_2_m": {"rtx_in_grid": share(np.count_nonzero(seen & (to_occ <= close)), n_seen),
                             "grid_in_rtx": share(np.count_nonzero(surface & (to_seen <= close)), n_surf)},
            "max_range_m": float(max_range)}


def check(run_dir, s) -> dict:
    """The LiDAR check of a carryover flat-hold run of a path tour against the storey-draw s (an
    dr_isaac.IsaacStorey): clearances, the count below the clearance line and the agreement (module docstring).
    ValueError for a run, its outputs or a storey-draw that do not belong together (module docstring)."""
    folder = os.path.abspath(str(run_dir))
    run_bytes = _read(os.path.join(folder, "run.json"))
    rec = paths.decode_json(run_bytes, os.path.join(folder, "run.json"))
    want = {"variant": VARIANT, "pass": PASS, "mode": MODE, "placement": PLACEMENT}
    differ = [f"{k} {rec.get(k)!r}" for k, v in want.items() if rec.get(k) != v]
    if differ:
        raise ValueError(f"{paths.posix(folder)} is not a {VARIANT} {PASS}-{MODE} run placed with held poses: "
                         f"{', '.join(differ)}")
    tour = rec.get("tour")
    if not paths.is_plain(tour):
        raise ValueError(f"{paths.posix(folder)}: run.json names no plain tour ({tour!r})")
    try:
        content = traj_read.read(tour)
    except (OSError, ValueError) as e:
        raise ValueError(f"the tour {tour} of {paths.posix(folder)} cannot be read ({e})") from None
    meta = content["meta"]
    pc = meta.get("path_check")
    if not isinstance(pc, dict) or meta.get("vehicle") != VEHICLE or SENSOR not in (meta.get("lidars") or {}):
        raise ValueError(f"the tour {tour} is not a path tour of {SELF}")
    files = _tour_files(tour)
    if rec.get("trajectory") != files:
        raise ValueError(f"{paths.posix(folder)} was made from other files of the tour {tour} than the present ones")
    out_path = os.path.join(folder, "out", "out.json")
    if not os.path.isfile(paths.check_allowed(out_path)):
        raise ValueError(f"{paths.posix(out_path)} is missing: sensor_out.py has not finished the run")
    out_bytes = _read(out_path)
    if paths.decode_json(out_bytes, out_path).get("run_json_sha256") != paths.sha256(run_bytes):
        raise ValueError(f"{paths.posix(out_path)} belongs to another run.json than the present one")
    if (meta.get("draw") != s.draw or int(pc["storey"]) != int(s.storey_index)
            or abs(float(pc["floor_top"]) - float(s.floor_top)) > 1e-9):
        raise ValueError(f"the tour {tour} flies draw {meta.get('draw')} storey {pc['storey']}, not {s.key}")
    rate = float(meta["lidars"][SENSOR]["rate_hz"])
    mount = [float(v) for v in meta["lidars"][SENSOR]["mount"]]
    count = int((rec.get("sweeps") or {}).get(SENSOR, 0))
    missing = [int(sw) for sw in pc["sweeps"] if int(sw) >= count]
    if missing:
        raise ValueError(f"{paths.posix(folder)} stored {count} sweeps of {SENSOR}, not the sample sweeps {missing}")
    per = float(rec.get("step_hz") or 0) / rate
    n = int(round(per))
    if n < 1 or abs(per - n) > 1e-9:
        raise ValueError(f"{paths.posix(folder)}: the step {rec.get('step_hz')!r} Hz is not whole frames a sweep")
    frames = paths.decode_npz(_read(os.path.join(folder, "frames.npz")), "frames.npz")
    held = np.asarray(frames[f"{SENSOR}_pose"], np.float64).reshape(-1, 7)
    z = float(s.floor_top) + I.FLIGHT_H_M
    poses, near = [], []
    for k, (x, y), sw in zip(pc["path_index"], pc["samples"], pc["sweeps"]):
        x, y, sw = float(x), float(y), int(sw)
        rows = held[sw * n:(sw + 1) * n]
        at = np.array([x + mount[0], y + mount[1], z + mount[2]])
        if len(rows) != n or np.abs(rows[:, :3] - at).max() > POSE_TOL_M:
            raise ValueError(f"{paths.posix(folder)}: the sweep {sw} was not held at path pose {k}")
        name = os.path.join(folder, "out", "lidar", SENSOR, f"{sw}.npz")
        a = paths.decode_npz(_read(name), name)
        pts = np.asarray(a["points_scene"], np.float64).reshape(-1, 3)
        hit = np.asarray(a["hit"], bool).reshape(-1) & np.all(np.isfinite(pts), axis=1)
        band = pts[hit & (np.abs(pts[:, 2] - z) <= BAND_M)]
        d = np.hypot(band[:, 0] - x, band[:, 1] - y)
        near.append(band[d <= MAX_RANGE_M, :2])
        poses.append({"path_index": int(k), "sweep": sw, "x": x, "y": y,
                      "clearance_m": float(d.min()) if len(d) else None, "band_returns": int(len(band))})
    seen = [p["clearance_m"] for p in poses if p["clearance_m"] is not None]
    return {"key": s.key, "draw": s.draw, "storey": int(s.storey_index),
            "run": f"{rec['variant']}/{tour}/{rec['pass']}-{rec['mode']}", "tour": tour, "sensor": SENSOR,
            "every": int(pc["every"]), "samples": len(poses), "flight_z": z, "band_m": BAND_M,
            "clearance_line_m": CLEARANCE_M, "max_range_m": MAX_RANGE_M,
            "min_clearance_m": min(seen) if seen else None,
            "poses_below_0_25": int(sum(c < CLEARANCE_M for c in seen)), "poses": poses,
            "agreement": agreement(s.true, [[p["x"], p["y"]] for p in poses],
                                   np.concatenate(near) if near else np.zeros((0, 2))),
            "source": pc.get("source"), "tour_files": files, "run_json_sha256": paths.sha256(run_bytes),
            "out_json_sha256": paths.sha256(out_bytes)}


# ------------------------------------------------------------------------------------------------ CLI
def _shown(path: str) -> str:
    full = os.path.abspath(path)
    root = os.path.abspath(I.REPO) + os.sep
    return (full[len(root):] if full.startswith(root) else full).replace(os.sep, "/")


def _cmd_tour(a) -> int:
    with open(a.episode, "rb") as f:
        data = f.read()
    ep = json.loads(data.decode("utf-8"))
    res = ep["result"] if "result" in ep else ep        # Task 3's file: run_episode's dict under "result"
    for k in ("draw", "storey", "key"):
        if res is not ep and res.get(k) != ep.get(k):
            raise ValueError(f"{a.episode}: result {k} {res.get(k)!r} is not the episode's {k} {ep.get(k)!r}")
    draw, storey = ep["draw"], int(ep["storey"])
    if ep.get("key") not in (None, f"{draw}_s{storey}"):
        raise ValueError(f"{a.episode}: key {ep.get('key')!r} is not draw {draw} storey {storey}")
    base = os.path.splitext(os.path.basename(a.episode))[0]
    stem = a.stem or f"lidar_{os.path.basename(os.path.dirname(os.path.abspath(a.episode)))}_{base}"
    source = {"episode": _shown(a.episode), "episode_sha256": hashlib.sha256(data).hexdigest(),
              "policy": ep.get("policy"), "key": ep.get("key"), "deterministic": ep.get("deterministic"),
              "sample_seed": ep.get("sample_seed")}
    print(write_path_tour(stem, res["path"], draw, storey, a.every, source, a.dataset))
    return 0


def _cmd_check(a) -> int:
    parts = a.run.replace("\\", "/").split("/")
    if len(parts) != 3:
        raise SystemExit(f"--run {a.run!r} is not <variant>/<tour>/<pass>-<mode>")
    folder = m4_paths.m4_folder("tour_runs", *parts)
    name = a.out or parts[1]
    if not paths.is_plain(name):
        raise SystemExit(f"--out {name!r} is not a plain name")
    target = os.path.join(OUT, name + ".json")
    if os.path.exists(target):
        raise FileExistsError(f"{target} exists: rename it to {target}.<YYYYmmdd-HHMM> first")
    meta = traj_read.read(parts[1])["meta"]
    pc = meta.get("path_check") or {}
    s = I.load_storey(meta["draw"], int(pc["storey"]), meta["dataset"])
    data = (json.dumps(check(folder, s), indent=1, allow_nan=False) + "\n").encode("utf-8")
    os.makedirs(OUT, exist_ok=True)
    with open(target, "xb") as f:
        f.write(data)
    print(target)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LiDAR check of the flown paths (drone Isaac test, Task 6).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tour", help="write the hold-mode tour of an episode's path")
    t.add_argument("--episode", required=True)
    t.add_argument("--stem")
    t.add_argument("--every", type=int, default=EVERY)
    t.add_argument("--dataset", default=I.DATASET)
    c = sub.add_parser("check", help="check a carryover flat-hold run after sensor_out.py")
    c.add_argument("--run", required=True, help="<variant>/<tour>/<pass>-<mode>")
    c.add_argument("--out")
    a = ap.parse_args(argv)
    return _cmd_tour(a) if a.cmd == "tour" else _cmd_check(a)


if __name__ == "__main__":
    sys.exit(main())
