"""The tour builder and the check tours (M4 Task 17).

A tour is built from the BIM and the dataset alone: the robot on one storey, through the goals of three of its targets
(goals.goals_for_storey) from a seeded start (goals.start_cell), planned on robot.py's occupancy grid of the storey
(robot_grid) and driven by ground_tour; the drone from one stored drone pose of the draw to the next, each a hover
point, planned on a grid of free sphere centres and flown as minimum-snap legs (drone_tour). The trajectory
(trajectory.from_ground or from_drone) and its three records, the IMU's, the odometry's and the read-outs', are built in
memory by content and written by build into m4_folder('trajectories'): <tour>.npz and <tour>.json (trajectory.write),
then <tour>_imu, <tour>_odometry and <tour>_readouts, each npz first and its json last, holding the npz's sha256 and the
code hashes. Nothing is overwritten: every target is checked before the first file is written.

Interface:
    SEED = 20261210; CODE_FILES (the module's import closure); RECORDS = ('imu', 'odometry', 'readouts')
    robot_grid(world, storey, radius) -> robot.OccupancyGrid: the world's prisms that meet the band floor top + 0.05 to
        + 1.6 m of the storey, as their plan rectangles, the slabs of any storey that meet the band (world.band_slabs)
        as their outer rings, and the holes of the storey's floor slabs as obstacles, within the outline of the
        storey's largest floor slab, at 0.1 m with the radius. A slab in the band blocks its whole outline, its holes
        included, which is more cautious than vehicles.js groundStatus, whose disc may stand in a hole wider than
        itself; the final review of M4 found that without these slabs a tour of the site's storey could pass under
        the base scene's raised ground-floor slab, which stands 0.45 to 0.6 m high.
    drone_goals(dataset, draw) -> list[dict]: the draw's drone poses (meta.json's camera pose, unchanged) in frame
        order, read through frame_ref.iter_frames (confirm_base_dataset first).
    check_draw(dataset) -> str: the first draw of the dataset's frames.json, in its order, with at least two drone
        frames and stage folders in both M3 variants; ValueError when there is none.
    records(traj, prof, seed) -> {'imu', 'odometry', 'readouts'}: the browser records with seed_for(seed,
        'imu_browser') and seed_for(seed, 'odometry_browser'), the device records with the tour's seed.
    content(vehicle, kind, dataset, draw, storey, tour, seed, sampling=None, package=None, scene_draw=None) -> dict
        {'trajectory', 'imu', 'odometry', 'readouts'}; package defaults to the base scene package and scene_draw to
        the draw's record in frames.json; the robot's storey is the one given; the drone flies the draw's first two
        drone poses.
    record_bytes(record) -> (npz bytes, json bytes) of a record.
    build(vehicle, kind, dataset, draw, storey, tour, seed, sampling=None, package=None, scene_draw=None) -> list
        the stems written, in order.
    largest(traj) -> {'speed', 'acceleration', 'tilt_deg'}: the largest values on the 1 ms grid.
    parse(argv) -> argparse.Namespace with .sampling (None for SAMPLING_CHECK) and the options; main(argv) builds one
        tour and writes one LOG.md line.
The module imports no engine.
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np

import collision
import drone_tour as D
import frame_ref
import frozen
import goals as GO
import ground_tour as GT
import imu
import jsnum
import m4_paths
import odometry
import paths
import profiles
import raycast
import readouts
import trajectory

SEED = 20261210
RECORDS = ("imu", "odometry", "readouts")
CODE_FILES = ("camera.py", "clutter.py", "collision.py", "drone_tour.py", "frame_ref.py", "frozen.py", "goals.py",
              "ground_tour.py", "imu.py", "jsmath.py", "jsnum.py", "labels.py", "m4_paths.py", "meshes.py",
              "odometry.py", "parts.py", "paths.py", "pointmap.py", "profiles.py", "raycast.py", "readouts.py",
              "scene_pkg.py", "site_extra.py", "states.py", "tour_build.py", "traj_read.py", "trajectory.py")
DRONE_MARGIN_M = 8.0


def _corners(cx, cy, ux, uy, a, b) -> np.ndarray:
    return np.array([(cx + su * a * ux - sv * b * uy, cy + su * a * uy + sv * b * ux)
                     for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))], float)


def _area(ring) -> float:
    r = np.asarray(ring, float)
    return 0.5 * float(np.dot(r[:, 0], np.roll(r[:, 1], -1)) - np.dot(r[:, 1], np.roll(r[:, 0], -1)))


def robot_grid(world, storey: int, radius: float):
    """robot.py's occupancy grid of a storey (module docstring)."""
    robot = frozen.load("robot")
    top = float(world.floor_top(storey))
    lo, hi = top + collision.BAND[0], top + collision.BAND[1]
    obstacles = [_corners(*b[3:9]) for b in world.summary()["boxes"] if b[10] > lo and b[9] < hi]
    obstacles += [np.asarray(outer, float) for outer, _ in world.band_slabs(lo, hi) if len(outer) >= 3]
    slabs = world.floor_slabs(storey)
    if not slabs:
        raise ValueError(f"storey {storey} has no floor slab")
    boundary = max(slabs, key=lambda s: abs(_area(s[0])))[0]
    for _, holes in slabs:
        obstacles += [np.asarray(h, float) for h in holes if len(h) >= 3]
    return robot.OccupancyGrid(obstacles, np.asarray(boundary, float), res=0.1, radius=float(radius))


def _slab_box(world, storey: int) -> tuple:
    pts = np.concatenate([np.asarray(outer, float) for outer, _ in world.floor_slabs(storey)])
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def drone_goals(dataset: str, draw: str) -> list[dict]:
    """The draw's stored drone poses in frame order (module docstring)."""
    folder = os.path.join(paths.DATASETS_DIR, dataset)
    return [dict(m["camera"]["pose"]) for _, _, _, m in frame_ref.iter_frames(folder)
            if m.get("mode") == "drone" and frame_ref.draw_key(m) == draw]


def _frame_list(dataset: str) -> dict:
    return paths.read_json(paths.frames_json(dataset))


def check_draw(dataset: str) -> str:
    """The check draw of a dataset (module docstring)."""
    folder = os.path.join(paths.DATASETS_DIR, dataset)
    drones: dict[str, int] = {}
    for _, _, _, m in frame_ref.iter_frames(folder):
        if m.get("mode") == "drone":
            key = frame_ref.draw_key(m)
            drones[key] = drones.get(key, 0) + 1
    seen = []
    for rec in _frame_list(dataset)["frames"]:
        draw = rec["draw"]
        if draw in seen:
            continue
        seen.append(draw)
        staged = all(os.path.isdir(os.path.join(paths.run_folder("stages", dataset, v), draw)) for v in paths.VARIANTS)
        if drones.get(draw, 0) >= 2 and staged:
            return draw
    raise ValueError(f"no draw of {dataset}'s frame list has two drone frames and stages in both variants")


def _scene_draw(dataset: str, draw: str) -> dict:
    for rec in _frame_list(dataset)["frames"]:
        if rec["draw"] == draw:
            return rec["scene_draw"]
    raise ValueError(f"the frame list of {dataset} has no record of the draw {draw}")


def _first_target_storey(dataset: str, draw: str) -> int:
    folder = os.path.join(paths.DATASETS_DIR, dataset)
    for _, _, _, m in frame_ref.iter_frames(folder):
        if m.get("mode") == "target" and frame_ref.draw_key(m) == draw:
            return int(m["camera"]["storey"])
    raise ValueError(f"the draw {draw} of {dataset} has no target frame")


def _inputs(package: str) -> dict:
    return {name: paths.sha256(paths.read_bytes(os.path.join(package, name))) for name in ("scene.json",
                                                                                         "geometry.bin")}


def records(traj: dict, prof: dict, seed: int) -> dict:
    """The tour's IMU, odometry and read-out records (module docstring)."""
    if prof["kind"] == "browser":
        imu_rec = imu.browser_record(traj, jsnum.seed_for(seed, "imu_browser"))
        odo = odometry.browser_record(traj, jsnum.seed_for(seed, "odometry_browser"))
    else:
        imu_rec = imu.device_record(traj, prof, seed)
        odo = odometry.device_record(traj, prof, seed)
    return {"imu": imu_rec, "odometry": odo, "readouts": readouts.per_sample(traj, odo, prof)}


def _drone_legs(world, poses: list, prof: dict) -> tuple[list, list]:
    legs, gimbals = [], []
    for a, b in zip(poses, poses[1:]):
        pa = (float(a["x"]), float(a["y"]), float(a["z"]))
        pb = (float(b["x"]), float(b["y"]), float(b["z"]))
        p0, p1 = -float(a["pitch_deg"]), -float(b["pitch_deg"])
        margin = DRONE_MARGIN_M
        for _ in range(3):
            lo = np.minimum(pa, pb) - margin
            hi = np.maximum(pa, pb) + margin
            try:
                grid = D.free_grid(world, (lo, hi), prof["radius"])
                leg = D.plan_leg(grid, world, pa, pb, math.radians(float(a["yaw_deg"])),
                                 math.radians(float(b["yaw_deg"])), prof, p1 - p0)
                break
            except ValueError:
                margin *= 2
        else:
            raise ValueError(f"no free leg from {pa} to {pb} within {margin / 2} m of their box")
        legs.append(leg)
        gimbals.append((p0, p1))
    return legs, gimbals


def content(vehicle, kind, dataset, draw, storey, tour, seed, sampling=None, package=None, scene_draw=None) -> dict:
    """The tour's trajectory and its three records, in memory (module docstring)."""
    prof = profiles.profile(vehicle, kind)
    package = package or os.path.join(paths.SCENES_DIR, paths.SCENE_ID)
    scene_draw = scene_draw if scene_draw is not None else _scene_draw(dataset, draw)
    world = collision.build_world(package, scene_draw, kind)
    meta = {"tour": tour, "seed": int(seed), "dataset": dataset, "draw": draw, "inputs": _inputs(package),
            "scene_draw": scene_draw}
    if vehicle == "robot":
        grid = robot_grid(world, storey, prof["radius"])
        meshes = raycast.SceneMeshes(package, scene_draw)
        goals = GO.goals_for_storey(world, grid, meshes, package, scene_draw, storey, seed, prof, n_targets=3)
        start = GO.start_cell(grid, _slab_box(world, storey), seed)
        result = GT.run_ground_tour(grid, start, goals, seed, prof)
        traj = trajectory.from_ground(result, tuple(result["start"]), prof, meta, world, storey, sampling)
    else:
        poses = drone_goals(dataset, draw)[:2]
        if len(poses) < 2:
            raise ValueError(f"the draw {draw} of {dataset} has fewer than two drone poses")
        legs, gimbals = _drone_legs(world, poses, prof)
        flights = D.split_flights([leg.duration for leg in legs], prof["flight_time_s"])
        meta["goals"] = [{"pose": dict(p)} for p in poses]
        traj = trajectory.from_drone(legs, gimbals, flights, prof, meta, world, sampling)
    return {"trajectory": traj, **records(traj, prof, seed)}


def record_bytes(record: dict) -> tuple[bytes, bytes]:
    """The npz and json bytes of a record: its arrays (trajectory's fixed-date npz) and its meta with the npz's sha256
    and the code hashes."""
    npz = trajectory._npz(record["arrays"])
    meta = dict(record["meta"])
    meta.update({"npz_sha256": paths.sha256(npz), "code": paths.code_hashes(*CODE_FILES)})
    return npz, paths.json_bytes(meta)


def build(vehicle, kind, dataset, draw, storey, tour, seed, sampling=None, package=None, scene_draw=None) -> list:
    """Build and write a tour (module docstring); FileExistsError before anything is written when a target exists."""
    return _build(vehicle, kind, dataset, draw, storey, tour, seed, sampling, package, scene_draw)[0]


def _build(vehicle, kind, dataset, draw, storey, tour, seed, sampling=None, package=None, scene_draw=None):
    if not paths.is_plain(tour):
        raise ValueError(f"{tour!r} is not a plain tour name")
    folder = m4_paths.m4_folder("trajectories")
    stems = [tour] + [f"{tour}_{name}" for name in RECORDS]
    for stem in stems:
        for ext in (".npz", ".json"):
            p = os.path.join(folder, stem + ext)
            if os.path.exists(p):
                raise FileExistsError(f"{p} exists: {paths.rename_text(p)}")
    c = content(vehicle, kind, dataset, draw, storey, tour, seed, sampling, package, scene_draw)
    trajectory.write(tour, c["trajectory"])
    for name in RECORDS:
        npz, js = record_bytes(c[name])
        paths.write_new(os.path.join(folder, f"{tour}_{name}.npz"), npz)
        paths.write_new(os.path.join(folder, f"{tour}_{name}.json"), js)
    return stems, c


def parse(argv=None) -> argparse.Namespace:
    """The command line's options; .sampling is None (SAMPLING_CHECK) when neither sampling option is given."""
    ap = argparse.ArgumentParser(description="Build an M4 tour and its records in work/out/isaac/m4/trajectories.")
    ap.add_argument("--vehicle", required=True, choices=profiles.VEHICLES)
    ap.add_argument("--profile", required=True, choices=profiles.KINDS)
    ap.add_argument("--dataset", required=True, type=lambda s: paths.folder_name(s, "dataset"))
    ap.add_argument("--draw")
    ap.add_argument("--storey", type=int)
    ap.add_argument("--tour", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--camera-hz", type=float)
    ap.add_argument("--lidar-window-s")
    a = ap.parse_args(argv)
    if a.camera_hz is None and a.lidar_window_s is None:
        a.sampling = None
    else:
        window = trajectory.SAMPLING_CHECK["lidar_window_s"] if a.lidar_window_s is None else (
            None if a.lidar_window_s == "all" else float(a.lidar_window_s))
        a.sampling = {"camera_hz": trajectory.SAMPLING_CHECK["camera_hz"] if a.camera_hz is None else a.camera_hz,
                      "lidar_window_s": window}
    return a


def largest(traj: dict) -> dict:
    """The largest speed |v|, acceleration |a| and tilt (the angle between the body's z axis and the vertical) of a
    trajectory, from trajectory.evaluate at every 1 ms from 0 to its duration (a grid that holds every 200 Hz
    sample)."""
    n = int(math.floor(float(traj["meta"]["duration_s"]) * 1000.0 + 1e-6)) + 1
    speed = acc = cos_tilt = None
    for k in range(n):
        row = trajectory.evaluate(traj, k / 1000.0)
        s, a = float(np.linalg.norm(row["v"])), float(np.linalg.norm(row["a"]))
        c = float(trajectory._matrix(row["q"])[2, 2])
        speed = s if speed is None else max(speed, s)
        acc = a if acc is None else max(acc, a)
        cos_tilt = c if cos_tilt is None else min(cos_tilt, c)
    return {"speed": speed, "acceleration": acc, "tilt_deg": math.degrees(math.acos(min(1.0, max(-1.0, cos_tilt))))}


def main(argv=None) -> None:
    a = parse(argv)
    draw = a.draw or check_draw(a.dataset)
    storey = a.storey
    if a.vehicle == "robot" and storey is None:
        storey = _first_target_storey(a.dataset, draw)
    stems, c = _build(a.vehicle, a.profile, a.dataset, draw, storey, a.tour, a.seed, a.sampling)
    meta = c["trajectory"]["meta"]
    big = largest(c["trajectory"])
    sampling = meta["sampling"]
    goals = len(meta["goals"])
    flights = len(meta["flights"]) if meta.get("flights") else 1
    window = "the whole tour" if sampling["lidar_window_s"] is None else f"{sampling['lidar_window_s']:g} s"
    words = {"robot": "the ground robot", "drone": "the drone"}[a.vehicle]
    paths.log_line(f"A check tour of {words} in the {a.profile} profile on the check draw of {a.dataset} was written "
                   f"with its IMU, odometry and read-out records to {paths.shown(m4_paths.m4_folder('trajectories'))}, "
                   f"{goals} goals in {flights} flight{'s' if flights != 1 else ''}, {meta['duration_s']:.2f} s long, "
                   f"camera samples at {sampling['camera_hz']:g} Hz and LiDAR sweeps over {window}; the largest "
                   f"speed was {big['speed']:.3f} m/s, acceleration {big['acceleration']:.3f} m/s^2 and tilt "
                   f"{big['tilt_deg']:.2f} deg.")
    print(" ".join(stems))


if __name__ == "__main__":
    main()
