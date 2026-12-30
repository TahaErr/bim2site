"""The checks of the M4 design's section 8.10 (M4 Task 20): the carry-over group, in the browser profile against the
browser's own code, and the validation group, in the device profile.

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/m4_checks.py --group carry_over|validation

Each group writes m4_folder('checks', <group>)/report.md and then report.json (last), never over an existing file
(SystemExit with paths.rename_text), and the CLI writes one LOG.md line per group with each check's result. A check is
{name, ok, numbers, limit, source, result}: ok True or False against its limit, or None with limit None for a number
that is only reported (result 'reported'); a check that raises is a FAIL with the error among its numbers. The limits
are the plan's (Task 20), fixed before any run; a FAIL is a result and never a reason to change a check.

The carry-over group (each check takes a tour of the browser profile and refuses another with ValueError):
- the collision port: n_queries calls per public method (query_calls, seeded) in the check draw's browser world,
  each answer equal to vehicles.js CollisionWorld's in node (vehicles_ref.mjs 'calls'), bitwise (same);
- the robot's tracker: ground_tour.run_ground_tour with the browser profile against robot.py run_tour (frozen) on
  the robot's browser tour's grid, start, goals and seed, rebuilt as tour_build.content builds them, every array and
  number equal bitwise (same_result);
- the key-driven drone: vehicles.Drone over n_steps scripted steps from the scene's start against vehicles.js Drone
  in node (vehicles_ref.mjs 'drive'), every step's state equal bitwise;
- the IMU and odometry records of the browser tours: the stored records against lidar.js imuFrom and sensors.js
  Odometry in node (sensors_ref.mjs 'imuFrom' and 'odometry') on the same calls and seeds, bitwise;
- the RTX LiDAR of the hold runs against lidar.js scan without noise (sensors_ref.mjs 'scan') at the same held poses,
  on the page's triangle list (page_soup), each RTX hit paired with the beam nearest to its direction in the sensor
  frame (lidar_agreement); at least 98 % of the beams that both hit agree on the element and at least 99 % of those
  lie within 0.02 m in range, pooled over each LiDAR's sweeps; the class share and the per-sweep minima reported;
  reported beside each, without a limit (the M4 addendum of 12 Dec 2026), the same agreement for the data's labels,
  the hold run's returns with the labels of its tie run by the tie rule (tie_rule.merge_returns);
- at each stored drone pose of the drone's browser tour: the colour-static run's labels (decoded through each frame's
  own labels.json, pre-flight M30) equal M3's inset raw labels of that frame bitwise, its HDR meets M3's repeat rule
  with M3's HDR as the reference (render_frames.hdr_difference), and the flat-hold run's depth equals M3's flat depth
  bitwise.

The validation group (each check takes the device profile; the colour label rows, the outputs rows and the rebuilt
tours also read the browser tours):
- the flat-moving against the flat-static runs of the device tours (design 8.10's carry-over item, which runs on the
  device tours): the camera's and the D455's class, instance and depth images equal, bitwise, decoded (M30); and from
  the M4 addendum of 12 Dec 2026 the tie-moving against the tie-static runs by the same rule;
- reported beside the carry-over check: the drone's device tour at the same stored poses against M3's full renders;
- the IMU without noise (imu.device_exact) against central differences of the trajectory at every step middle of the
  robot's tour and every 0.01 s of the drone's, within 1e-3 m/s^2 and 1e-4 rad/s (Task 8);
- every limit of each device tour on a 1 ms grid, with the slack of Tasks 5 and 6's tests (1e-12, and 1e-9 for the
  drone's kinematic limits);
- profiles.payload_check and mount_check of both vehicles;
- every stored device sweep: probe_lidar.check_beams (each beam present as a hit or a miss, every hit within 0.01 deg
  of its channel's elevation and its column's azimuth), the tie runs' sweeps in rows of their own;
- the probe's wall returns of the three device LiDARs after add_noise, pooled over n_noise_draws noise streams
  (noise_rng(SEED, sensor, i)): each range bin of the sigma table with more than 500 samples within 5 % of its sigma
  (Task 10's rule), the first stream alone reported;
- the D455 on the probe's wall at 4 m (|depth - 4| <= 1 mm): the rms of depth_cam.apply's error within 5 % of 2 % of
  4 m, with depth_cam.rng(SEED, 0), the first 50 frames' range reported;
- both IMUs' white noise and bias floor (Task 8's test_device_noise_statistics), within 10 %;
- auto exposure on Task 14's synthetic scenes;
- the device odometry's checks of Task 9 on their synthetic inputs, with their fixed values;
- the square test's e_max, reported (limit None), for the values of the plan;
- the repeat runs against the first samples of the moving runs: labels (decoded), depths and LiDAR returns equal,
  colour within M3's repeat rule, and their sensor outputs (Task 19) equal to those of the same samples; from the M4
  addendum the tie repeat run by the flat repeat run's rule, and the data's camera labels among the outputs, each in a
  row of its own;
- every run of Task 18 has its outputs with the seeds of every stream it draws; and from the M4 addendum every tie run
  is named, with its run.json's sha256, by its flat run's outputs, in a row of its own;
- reported, without a limit (the M4 addendum of 12 Dec 2026): on each colour run, the colour pass's own labels (the
  inset stage that the colour image shows) against the data's camera labels (the paired flat run's out/camera, by the
  tie rule) and against the flat pass's own labels;
- each check tour, rebuilt in memory by tour_build.content from its recorded inputs, equal to its files.

Interface: GROUPS, GROUP_WORDS, CHECKS ({group: check functions}), SEED, TOURS, TOUR_WORDS, SENSOR_WORDS, CODE_FILES
(the import closure), LIDAR_ELEMENT_MIN, LIDAR_RANGE_MIN, LIDAR_RANGE_TOL_M, RTX_NEAR_M, KINDS and KIND_BODY, KIND_PART,
KIND_DECK, KIND_PROP, KIND_CLUTTER, KIND_GROUND, LOWER_M; Sources (the inputs, sizes and run lists; a test overrides its
methods); Oracle(folder)(script, request) -> dict; check(name, ok, numbers, limit, source) -> dict;
guarded(name, fn, *args) -> list[dict]; same(a, b), same_result(ref, got) -> str | None, query_calls(world, seed, n),
node_draw(draw); page_ground(meta) -> (2, 3, 3); page_bar(part) -> (32, 3, 3); page_soup(package, scene_draw) -> dict;
page_table(preset, oracle) -> dict; beam_dirs(table) -> (N, 3); page_scan(soup, preset, poses, oracle, batch=100) ->
list[dict]; lidar_agreement(sweeps, scans, table, k_of_beam=None) -> dict; the check functions check_<name>(src) ->
list[dict] (one row per tour, LiDAR, vehicle or record, each row failing alone through guarded);
run_group(name, src=None) -> dict; parse_args(argv), main(argv) -> int.

It reads the tours and their records (traj_read; work/out/isaac/m4/trajectories), the runs and their outputs
(D:/isaac/out/m4/tour_runs), the probe files through the pinned record and its addendum, M3's raw renders and M3's
comparison report, the draw manifests (encode.load_draw), the base scene package, the dataset's frames for the rebuilt
tours (tour_build.content) and the frozen robot.py (frozen.load), through the guards of paths. It runs node on
node/vehicles_ref.mjs and node/sensors_ref.mjs (request and response files in ISX_OUT/m4/check_oracle) and writes only
the reports, the oracle's files and LOG.md. Its scripts/isaac imports are auto_exposure, clutter, collision, depth_cam,
drone_tour, encode, frozen, goals, ground_tour, imu, jsmath, jsnum, labels, lidar_model, look, m4_paths, meshes,
odometry, parts, paths, pointmap, probe_lidar, profiles, raycast, readouts, render_frames, replay, scene_pkg,
sensor_out, states, tie_rule, tour_build, traj_read, trajectory and vehicles, and scene_usd inside page_ground.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import platform
import struct
import subprocess
import sys
import time

import numpy as np

import auto_exposure
import clutter
import collision
import depth_cam
import encode
import frozen
import ground_tour as GT
import goals as GO
import imu
import jsmath
import jsnum
import labels
import lidar_model
import look
import m4_paths
import meshes
import odometry
import parts
import paths
import probe_lidar
import profiles
import raycast
import readouts
import render_frames
import replay
import scene_pkg
import states
import tie_rule
import tour_build
import traj_read
import trajectory
import vehicles
import drone_tour as D
import pointmap
import sensor_out

GROUPS = ("carry_over", "validation")
GROUP_WORDS = {"carry_over": "carry-over", "validation": "validation"}
SEED = tour_build.SEED
NODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node")
TOURS = ("robot_device", "robot_browser", "drone_device", "drone_browser")
TOUR_WORDS = {"robot_device": "the robot's device tour", "robot_browser": "the robot's browser tour",
              "drone_device": "the drone's device tour", "drone_browser": "the drone's browser tour"}
DEVICE_VARIANT, BROWSER_VARIANT = "full", "carryover"
SOURCE = "M4 design 8.10; plan Task 20"
# every scripts/isaac module of the import closure (conftest.import_closure), hashed into report.json
CODE_FILES = ("m4_checks.py", "auto_exposure.py", "camera.py", "clutter.py", "collision.py", "depth_cam.py",
              "drone_tour.py", "encode.py", "frame_ref.py", "frozen.py", "goals.py", "ground_tour.py", "imu.py",
              "inset.py", "isaac_app.py", "jsmath.py", "jsnum.py", "labels.py", "lidar_model.py", "look.py",
              "m4_paths.py", "meshes.py", "odometry.py", "parts.py", "paths.py", "pointmap.py", "probe_lidar.py",
              "profiles.py", "raycast.py", "readouts.py", "render_frames.py", "replay.py", "scene_pkg.py",
              "scene_usd.py", "sensor_out.py", "site_extra.py", "states.py", "tie_rule.py", "tour_build.py",
              "traj_read.py", "trajectory.py", "vehicles.py")
REPORT_MD, REPORT_JSON = "report.md", "report.json"
LIDAR_ELEMENT_MIN, LIDAR_RANGE_MIN, LIDAR_RANGE_TOL_M = 0.98, 0.99, 0.02
RTX_NEAR_M = 0.4                       # RTX's nearest return (minDistBetweenEchosM's default), reported
SENSOR_WORDS = {"vlp16": "the VLP-16", "lms111": "the LMS111", "os0_32": "the OS0-32",
                "ugv_3d": "the browser's 3D LiDAR", "ugv_2d": "the browser's 2D LiDAR",
                "drone_3d": "the browser's drone LiDAR"}


# ---------------------------------------------------------------------------------------------- records

def check(name: str, ok, numbers: dict, limit, source: str) -> dict:
    """A check's record: ok True or False with a limit, None with limit None (a reported number); ValueError for
    another pairing."""
    if (ok is None) != (limit is None):
        raise ValueError(f"{name}: a check with a limit passes or fails, and a reported number carries ok None")
    result = "reported" if ok is None else ("pass" if ok else "FAIL")
    return {"name": name, "ok": None if ok is None else bool(ok), "numbers": numbers, "limit": limit,
            "source": source, "result": result}


def guarded(name: str, fn, *args) -> list[dict]:
    """fn(*args)'s rows, or one FAIL row named name with the error when it raises (a row of a check that cannot run
    fails alone, and the other rows of its check stand)."""
    try:
        return fn(*args)
    except Exception as e:
        return [check(name, False, {"error": f"{type(e).__name__}: {e}"}, {"runs": "without an error"}, SOURCE)]


def _need(content: dict, kind: str, what: str) -> None:
    got = content["meta"]["profile"]["kind"]
    if got != kind:
        group = "carry-over" if kind == "browser" else "validation"
        raise ValueError(f"{what} is a {group} check and takes a tour of the {kind} profile, not of the {got} profile")


def _f(x):
    """A number for a record: a float, or None for NaN and the infinities (json_bytes refuses them)."""
    x = float(x)
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------------------------- JavaScript values

def same(a, b) -> bool:
    """a and b are the same JavaScript values: booleans equal, numbers equal with -0 told from 0 and NaN equal to NaN,
    lists element by element (test_collision's rule)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b if isinstance(a, bool) and isinstance(b, bool) else False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        return struct.pack("<d", fa) == struct.pack("<d", fb) or (math.isnan(fa) and math.isnan(fb))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def _enc(v):
    """A value as a request carries it: -0, NaN and the infinities as strings, lists element by element."""
    if isinstance(v, (list, tuple)):
        return [_enc(x) for x in v]
    if isinstance(v, dict):
        return {k: _enc(x) for k, x in v.items()}
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Infinity" if v > 0 else "-Infinity"
        if v == 0 and math.copysign(1.0, v) < 0:
            return "-0"
    return v


def same_result(ref, got, path: str = "") -> str | None:
    """None when ref and got are equal (dicts by key, got may add 'commands' at the top; arrays and floats bit for
    bit), else the path of the first difference (test_ground_tour's rule)."""
    if isinstance(ref, dict):
        keys = set(got) - ({"commands"} if path == "" and "commands" not in ref else set())
        if set(ref) != keys:
            return f"{path}: keys {sorted(set(ref) ^ keys)}"
        for k in ref:
            d = same_result(ref[k], got[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(ref, np.ndarray):
        if not (isinstance(got, np.ndarray) and ref.shape == got.shape
                and np.asarray(ref, np.float64).tobytes() == np.asarray(got, np.float64).tobytes()):
            return f"{path}: arrays differ"
        return None
    if isinstance(ref, (list, tuple)):
        if len(ref) != len(got):
            return f"{path}: lengths {len(ref)} and {len(got)}"
        for i, (a, b) in enumerate(zip(ref, got)):
            d = same_result(a, b, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(ref, float) and isinstance(got, float):
        if struct.pack("<d", ref) != struct.pack("<d", got) and not (math.isnan(ref) and math.isnan(got)):
            return f"{path}: {ref!r} != {got!r}"
        return None
    return None if ref == got else f"{path}: {ref!r} != {got!r}"


# -------------------------------------------------------------------------------------------- the oracles

SPECIAL_NUMBERS = {"-0": -0.0, "NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def _js_integer(text: str):
    value = int(text)
    return value if abs(value) <= 2 ** 53 else float(text)


def _special(value):
    if isinstance(value, str):
        return SPECIAL_NUMBERS.get(value, value)
    if isinstance(value, list):
        return [_special(v) for v in value]
    if isinstance(value, dict):
        return {k: _special(v) for k, v in value.items()}
    return value


class Oracle:
    """node scripts/isaac/node/<script> <request> <response> with run_node's contract (pre-flight M31): the request
    written new as compact JSON (NaN refused), the response a new file that node opens with 'wx', both in folder (it
    must pass paths.check_writable); numbers read as node's doubles and the strings of SPECIAL_NUMBERS as theirs. heads
    keeps each response's node version and the sha256 of the frozen browser files it names."""

    HEAD_KEYS = ("node", "vehicles_sha256", "lidar_sha256", "sensors_sha256", "three_sha256")

    def __init__(self, folder: str):
        self.folder = folder
        self.calls = 0
        self.bytes = 0
        self.heads = {}

    def __call__(self, script: str, request: dict) -> dict:
        paths.make_folder(self.folder)
        i = 0
        while any(os.path.exists(os.path.join(self.folder, f"{k}-{i}.json")) for k in ("request", "response")):
            i += 1
        req = paths.check_writable(os.path.join(self.folder, f"request-{i}.json"))
        res = paths.check_writable(os.path.join(self.folder, f"response-{i}.json"))
        paths.write_new(req, json.dumps(request, allow_nan=False, separators=(",", ":")).encode("utf-8"))
        try:
            subprocess.run(["node", os.path.join(NODE_DIR, script), req, res], check=True, timeout=3600,
                           capture_output=True)
        except subprocess.CalledProcessError as e:
            e.add_note(e.stderr.decode("utf-8", "replace"))
            raise
        data = paths.read_bytes(res)
        self.calls += 1
        self.bytes += len(data) + os.path.getsize(req)
        text = data.decode("utf-8")
        response = json.loads(text, parse_int=_js_integer)
        for k in self.HEAD_KEYS:
            if response.get(k) is not None:
                self.heads[k] = response[k]
        return _special(response) if any(f'"{s}"' in text for s in SPECIAL_NUMBERS) else response


# ------------------------------------------------------------------------------------------------ sources

class Sources:
    """Where the checks read their inputs: the real files by default (a test gives small synthetic ones)."""
    n_queries = 20000                  # calls per public method of the collision world
    n_steps = 600                      # the key-driven drone's scripted steps
    n_noise_draws = 100                # noise streams pooled on the probe's wall
    n_d455_frames = 50                 # the D455's frames whose range is reported
    lidar_runs = (("robot_browser", ("ugv_3d", "ugv_2d")), ("drone_browser", ("drone_3d",)))
    device_tours = ("robot_device", "drone_device")         # the tours of the tour checks
    run_tours = ("robot_device", "drone_device")            # the tours whose flat and tie runs are compared
    repeat_tour = "robot_device"
    repeat_samples = 10                                      # the plan's first 10 samples of the moving runs
    device_lidars = ("vlp16", "lms111", "os0_32")
    # the eleven runs of Task 18 (Step 5): (variant, tour, pass and mode)
    planned_runs = tuple((DEVICE_VARIANT, "robot_device", r) for r in ("flat-moving", "flat-static", "flat-repeat",
                                                                     "colour-moving", "colour-repeat")) + tuple(
        (DEVICE_VARIANT, "drone_device", r) for r in ("flat-moving", "flat-static", "colour-moving")) + (
        (BROWSER_VARIANT, "robot_browser", "flat-hold"), (BROWSER_VARIANT, "drone_browser", "flat-hold"),
        (BROWSER_VARIANT, "drone_browser", "colour-static"))
    # the seven tie runs of the M4 addendum (12 Dec 2026), one beside each flat run
    planned_tie_runs = tuple((DEVICE_VARIANT, "robot_device", r) for r in ("tie-moving", "tie-static",
                                                                         "tie-repeat")) + tuple(
        (DEVICE_VARIANT, "drone_device", r) for r in ("tie-moving", "tie-static")) + (
        (BROWSER_VARIANT, "robot_browser", "tie-hold"), (BROWSER_VARIANT, "drone_browser", "tie-hold"))

    def __init__(self):
        self.package = os.path.join(paths.SCENES_DIR, paths.SCENE_ID)
        self._oracle = None
        self._soups = {}

    def tour(self, name: str) -> dict:
        return traj_read.read(name)

    def tour_files(self, name: str) -> dict:
        """{file name: bytes} of the tour's trajectory and its three records."""
        folder = m4_paths.m4_folder("trajectories")
        out = {}
        for stem in [name] + [f"{name}_{r}" for r in tour_build.RECORDS]:
            for ext in (".npz", ".json"):
                out[stem + ext] = paths.read_bytes(os.path.join(folder, stem + ext))
        return out

    def record(self, name: str, kind: str) -> dict:
        folder = m4_paths.m4_folder("trajectories")
        stem = os.path.join(folder, f"{name}_{kind}")
        return {"arrays": paths.load_npz(stem + ".npz"),
                "meta": paths.decode_json(paths.read_bytes(stem + ".json"), f"{name}_{kind}.json")}

    def rebuild(self, name: str) -> dict:
        m = self.tour(name)["meta"]
        return tour_build.content(m["vehicle"], m["profile"]["kind"], m["dataset"], m["draw"], m.get("storey"),
                                  m["tour"], m["seed"], m.get("sampling"), package=self.package)

    def world(self, content: dict):
        return collision.build_world(self.package, content["meta"]["scene_draw"], content["meta"]["profile"]["kind"])

    def tracker_inputs(self, content: dict) -> tuple:
        """(grid, start, goals, seed) of a robot tour, rebuilt as tour_build.content builds them."""
        m = content["meta"]
        draw, storey, seed = m["scene_draw"], int(m["storey"]), int(m["seed"])
        prof = profiles.profile("robot", m["profile"]["kind"])
        world = collision.build_world(self.package, draw, m["profile"]["kind"])
        grid = tour_build.robot_grid(world, storey, prof["radius"])
        mesh = raycast.SceneMeshes(self.package, draw)
        goals = GO.goals_for_storey(world, grid, mesh, self.package, draw, storey, seed, prof, n_targets=3)
        start = GO.start_cell(grid, tour_build._slab_box(world, storey), seed)
        return grid, start, goals, seed

    def scene_start(self) -> dict:
        return scene_pkg.load_scene(self.package).meta["start"]

    def run(self, variant: str, tour: str, pass_mode: str) -> str:
        return m4_paths.m4_folder("tour_runs", variant, tour, pass_mode)

    def _all_run_folders(self) -> list[str]:
        root = m4_paths.m4_folder("tour_runs")
        out = []
        if not os.path.isdir(root):
            return out
        for variant in sorted(os.listdir(paths.check_allowed(root))):
            vdir = os.path.join(root, variant)
            if not os.path.isdir(vdir):
                continue
            for tour in sorted(os.listdir(paths.check_allowed(vdir))):
                tdir = os.path.join(vdir, tour)
                if not os.path.isdir(tdir):
                    continue
                out += [os.path.join(tdir, r) for r in sorted(os.listdir(paths.check_allowed(tdir)))
                        if os.path.isdir(os.path.join(tdir, r))]
        return out

    def run_folders(self) -> list[str]:
        """The run folders three levels under the tour runs (variant, tour, <pass>-<mode>), sorted; a folder kept aside
        under a time suffix is not one of them (kept_folders)."""
        out = []
        for folder in self._all_run_folders():
            try:
                sensor_out.run_of(folder)
            except ValueError:
                continue
            out.append(folder)
        return out

    def kept_folders(self) -> list[str]:
        """The folders beside the runs whose names are not a pass and mode: earlier runs kept under a time suffix."""
        current = set(self.run_folders())
        return [f for f in self._all_run_folders() if f not in current]

    def m3_folder(self, dataset: str, variant: str) -> str:
        return paths.run_folder("raw", dataset, variant)

    def m3_report(self, dataset: str, variant: str) -> list:
        """The frames of M3's comparison with the browser (OUT_DIR/m3/<dataset>/<variant>/report/report.json)."""
        path = os.path.join(paths.OUT_DIR, "m3", dataset, variant, "report", "report.json")
        return paths.decode_json(paths.read_bytes(path), "report.json")["frames"]

    def draw(self, dataset: str, draw: str, variant: str) -> dict:
        return encode.load_draw(dataset, draw, variant)

    def soup(self, scene_draw: dict) -> dict:
        key = json.dumps(scene_draw, sort_keys=True)
        if key not in self._soups:
            self._soups[key] = page_soup(self.package, scene_draw)
        return self._soups[key]

    def probe(self) -> tuple[dict, str]:
        """(the probe run's record, its folder), the record pinned (replay.PROBE_SHA256) and every file of it checked
        against the record's sha256 (pre-flight M24)."""
        path = os.path.join(m4_paths.m4_folder("checks"), replay.PROBE_RECORD)
        data = paths.read_bytes(path)
        if paths.sha256(data) != replay.PROBE_SHA256:
            raise ValueError(f"{paths.shown(path)} is not the pinned probe record")
        rec = paths.decode_json(data, replay.PROBE_RECORD)
        folder = m4_paths.m4_folder("probe", f"run_{replay.PROBE_RUN}")
        for name, want in rec["files"].items():
            sha = want["sha256"] if isinstance(want, dict) else want
            if paths.sha256(paths.read_bytes(os.path.join(folder, name))) != sha:
                raise ValueError(f"the probe file {name} is not the one its record names")
        return rec, folder

    def addendum(self) -> dict:
        """{sha256, record_sha256} of the addendum beside the pinned probe record (probe_run_<run>_plan_checks.json)."""
        name = f"probe_run_{replay.PROBE_RUN}_plan_checks.json"
        path = os.path.join(m4_paths.m4_folder("checks"), name)
        data = paths.read_bytes(path)
        return {"sha256": paths.sha256(data), "record_sha256": paths.decode_json(data, name).get("record_sha256")}

    def oracle(self) -> Oracle:
        """The oracle runner, its request and response files on the Isaac drive (ISX_OUT/m4/check_oracle)."""
        if self._oracle is None:
            self._oracle = Oracle(os.path.join(paths.ISX_OUT, m4_paths.M4, "check_oracle"))
        return self._oracle

    def tour_hashes(self, name: str) -> dict:
        """{'.json', '.npz'} sha256 of the tour's trajectory files, as run.json's 'trajectory' names them."""
        files = self.tour_files(name)
        return {ext: paths.sha256(files[name + ext]) for ext in (".json", ".npz")}

    def report_folder(self, group: str) -> str:
        return m4_paths.m4_folder("checks", group)


def _run_record(folder: str) -> dict:
    return paths.decode_json(paths.read_bytes(os.path.join(folder, "run.json")), "run.json")


def _json(path: str):
    return paths.decode_json(paths.read_bytes(path), os.path.basename(path))


# ---------------------------------------------------------------------------------------- the page's soup

KIND_BODY, KIND_PART, KIND_DECK, KIND_PROP, KIND_CLUTTER, KIND_GROUND = 0, 1, 2, 3, 4, 5
KINDS = (KIND_BODY, KIND_PART, KIND_DECK, KIND_PROP, KIND_CLUTTER, KIND_GROUND)
LOWER_M = -0.002                       # app.js rebuildSoup: columns, walls, beams and the non-deck panels
LOWERED_ROLES = ("column", "wall", "beam")


def _quat_axis(axis, angle):
    h = angle / 2
    s = math.sin(h)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h))


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (ax * bw + aw * bx + ay * bz - az * by, ay * bw + aw * by + az * bx - ax * bz,
            az * bw + aw * bz + ax * by - ay * bx, aw * bw - ax * bx - ay * by - az * bz)


def _compose(pos, q, scl) -> np.ndarray:
    """three.js Matrix4.compose's elements (column-major, as Matrix4.elements)."""
    x, y, z, w = q
    x2, y2, z2 = x + x, y + y, z + z
    xx, xy, xz = x * x2, x * y2, x * z2
    yy, yz, zz = y * y2, y * z2, z * z2
    wx, wy, wz = w * x2, w * y2, w * z2
    sx, sy, sz = scl
    return np.array([(1 - (yy + zz)) * sx, (xy + wz) * sx, (xz - wy) * sx, 0.0,
                     (xy - wz) * sy, (1 - (xx + zz)) * sy, (yz + wx) * sy, 0.0,
                     (xz + wy) * sz, (yz - wx) * sz, (1 - (xx + yy)) * sz, 0.0,
                     pos[0], pos[1], pos[2], 1.0])


def _soup_rows(base: np.ndarray, m: np.ndarray) -> np.ndarray:
    """sensors.js buildSoup's local points (x = three x, y = -three z, z = three y) of three.js points base (V, 3)
    under the matrix elements m, in doubles (before dz and the float32 store)."""
    x, y, z = base[:, 0], base[:, 1], base[:, 2]
    return np.column_stack([m[0] * x + m[4] * y + m[8] * z + m[12], -(m[2] * x + m[6] * y + m[10] * z + m[14]),
                            m[1] * x + m[5] * y + m[9] * z + m[13]])


def page_bar(part: dict) -> np.ndarray:
    """A clutter cylinder as the page draws it (app.js buildClutter): the unit bar CylinderGeometry(0.5, 0.5, 1, 8, 1)
    (meshes' port) under compose(position (cx, cz, -cy), R_y(yaw) [* R_z(-pi/2) when it lies along yaw, axis 'u'],
    scale (sx, sz, sy) [(sz, sx, sy) lying]), as (32, 3, 3) local doubles in the index order."""
    position, _, _, index = meshes._UNIT_BAR
    base = position.astype(np.float64)[index]
    q = _quat_axis((0.0, 1.0, 0.0), float(part.get("yaw") or 0.0))
    if part["axis"] == "u":
        q = _quat_mul(q, _quat_axis((0.0, 0.0, 1.0), -math.pi / 2))
        scl = (part["sz"], part["sx"], part["sy"])
    else:
        scl = (part["sx"], part["sz"], part["sy"])
    m = _compose((part["cx"], part["cz"], -part["cy"]), q, scl)
    return _soup_rows(base, m).reshape(-1, 3, 3)


def page_ground(meta: dict) -> np.ndarray:
    """app.js makeGround's soil as (2, 3, 3) local doubles: a scene_usd.GROUND_SIZE_M square at min(0, the first
    storey's floor_top, 0 when it is missing) - GROUND_DROP_M about the plan centre of the bounds, its two triangles in
    the order of scene_usd.GROUND_CORNERS (three.js PlaneGeometry laid flat). scene_usd is imported here, since it
    loads pxr where pxr is installed."""
    import scene_usd
    storeys = meta["storeys"]
    floor_top = storeys[0].get("floor_top") if storeys else None
    z = min(0.0, 0.0 if floor_top is None else float(floor_top)) - scene_usd.GROUND_DROP_M
    low, high = meta["bounds"]["min"], meta["bounds"]["max"]
    cx, cy = (low[0] + high[0]) / 2, (low[1] + high[1]) / 2
    half = scene_usd.GROUND_SIZE_M / 2
    corners = [(cx + sx * half, cy + sy * half, z) for sx, sy in scene_usd.GROUND_CORNERS]
    return np.array(corners, np.float64).reshape(-1, 3, 3)


def page_soup(package: str, scene_draw: dict) -> dict:
    """The triangle list of the page's LiDAR worker for a scene draw (app.js rebuildSoup and sensors.js buildSoup),
    with an element id and a class per triangle instead of the page's class ids alone: positions float32 (T, 9),
    element int32 (T,) (an element, a part's host, a page prop's id, a clutter item's id, -1 the ground), cls int32
    (T,), kind (KINDS), dz float32 (T,) (LOWER_M on the columns', walls' and beams' bodies and the non-deck panels),
    part_index int32 (T,) (the clutter part, -1 else) and clutter_parts. Bodies as raycast.SceneMeshes takes them,
    parts and props as parts.draw_parts and prop_parts give them, clutter boxes as meshes.box_mesh and cylinders as
    page_bar, and the ground as app.js makeGround lays it (scene_usd's size, drop and corners); no vehicle. Each point
    is computed in doubles and stored as float32 after dz is added, as buildSoup stores it."""
    pkg = scene_pkg.load_scene(package)
    n = len(pkg.meta["storeys"])
    eff = states.effective_for_draw(pkg.elements, n, scene_draw["requested"], scene_draw["mixed"],
                                    scene_draw["seeds"]["geometry"])
    code = labels.CODE
    groups = []                        # (element, class, kind, dz, tris (T, 3, 3) doubles, part index)

    def box(cx, cy, cz, sx, sy, sz, yaw, uv="merged"):
        return np.asarray(meshes.box_mesh(cx, cy, cz, sx, sy, sz, yaw, uv).points, np.float64).reshape(-1, 3, 3)

    for el in pkg.elements:
        if states.body_drawn(el, eff) and el.count > 0:
            v = scene_pkg.element_vertices(pkg, el)[:, :3].astype(np.float64)
            dz = LOWER_M if el.role in LOWERED_ROLES else 0.0
            groups.append((el.id, code[labels.class_of_role(el.role)], KIND_BODY, dz, v.reshape(-1, 3, 3), -1))
    dp = parts.draw_parts(pkg, eff)
    for host, vp in dp.vertical.items():
        for b in vp.boxes:
            c = code[labels.PART_CLASS[b.part]]
            dz = LOWER_M if c == code["panel"] else 0.0
            uv = "merged" if b.part in ("panel", "kicker") else "instanced"
            groups.append((host, c, KIND_PART, dz, box(b.cx, b.cy, b.cz, b.sx, b.sy, b.sz, b.yaw, uv), -1))
        for r in vp.bars:
            tris = np.asarray(meshes.bar_mesh(r.x, r.y, r.z0, r.z1, r.size).points, np.float64).reshape(-1, 3, 3)
            groups.append((host, code[labels.PART_CLASS["bar"]], KIND_PART, 0.0, tris, -1))
    for host, items in dp.deck.items():
        for it in items:
            if isinstance(it, parts.Plate):
                tris = np.asarray(meshes.plate_mesh(it.ring, it.holes, it.z0, it.z1).points,
                                  np.float64).reshape(-1, 3, 3)
            else:
                tris = box(it.cx, it.cy, it.cz, it.sx, it.sy, it.sz, it.yaw)
            groups.append((host, code[labels.PART_CLASS["deck"]], KIND_DECK, 0.0, tris, -1))
    page = clutter.page_layout(pkg, eff, scene_draw)
    for _, prop in page.props:
        for pp in parts.prop_parts(prop):
            if pp.shape == "cyl":
                tris = np.asarray(meshes.bar_mesh(pp.x, pp.y, pp.z0, pp.z1, pp.size).points,
                                  np.float64).reshape(-1, 3, 3)
            else:
                tris = box(pp.x, pp.y, 0.5 * (pp.z0 + pp.z1), pp.size, pp.size, pp.z1 - pp.z0, 0.0, "instanced")
            groups.append((prop.id, code["prop"], KIND_PROP, 0.0, tris, -1))
    clutter_parts = []
    for it in page.layout.items:
        cls = code[it["cls"]]
        for p in it["parts"]:
            k = len(clutter_parts)
            if p["shape"] == "box":
                tris = box(p["cx"], p["cy"], p["cz"], p["sx"], p["sy"], p["sz"], p["yaw"], "instanced")
                clutter_parts.append({"index": k, "item": it["id"], "shape": "box", "axis": None,
                                      **{f: float(p[f]) for f in ("cx", "cy", "cz", "sx", "sy", "sz", "yaw")}})
            else:
                tris = page_bar(p)
                clutter_parts.append({"index": k, "item": it["id"], "shape": "cyl", "axis": p["axis"],
                                      **{f: float(p.get(f) or 0.0) for f in ("cx", "cy", "cz", "sx", "sy", "sz",
                                                                              "yaw")}})
            groups.append((it["id"], cls, KIND_CLUTTER, 0.0, tris, k))
    groups.append((-1, code["ground"], KIND_GROUND, 0.0, page_ground(pkg.meta), -1))
    pos, element, cls, kind, dz, pidx = [], [], [], [], [], []
    for eid, c, k, d, tris, pi in groups:
        t = np.asarray(tris, np.float64).reshape(-1, 3, 3).copy()
        t[:, :, 2] += d
        pos.append(t.astype(np.float32).reshape(-1, 9))
        count = len(t)
        element.append(np.full(count, eid, np.int32))
        cls.append(np.full(count, c, np.int32))
        kind.append(np.full(count, k, np.int8))
        dz.append(np.full(count, d, np.float32))
        pidx.append(np.full(count, pi, np.int32))
    return {"positions": np.concatenate(pos), "element": np.concatenate(element), "cls": np.concatenate(cls),
            "kind": np.concatenate(kind), "dz": np.concatenate(dz), "part_index": np.concatenate(pidx),
            "clutter_parts": clutter_parts}


def _b64(array: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def _unb64(text: str, dtype: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=dtype).copy()


def page_table(preset: str, oracle) -> dict:
    """lidar.js beamAngles of a preset through the oracle: {elevations_deg, azimuths_deg, full_turn}."""
    got = oracle("sensors_ref.mjs", {"fn": "beamAngles", "presets": [preset]})["results"][0]
    pres = oracle("sensors_ref.mjs", {"fn": "presets"})["results"][preset]
    return {"elevations_deg": [float(v) for v in got["elevationDeg"]],
            "azimuths_deg": [float(v) for v in got["azimuthDeg"]], "full_turn": float(pres["hFovDeg"]) >= 360.0}


def beam_dirs(table: dict) -> np.ndarray:
    """The unit directions (channels x columns, 3) of a table, channel-major, in doubles."""
    el = np.radians(np.asarray(table["elevations_deg"], np.float64))
    az = np.radians(np.asarray(table["azimuths_deg"], np.float64))
    ch, col = np.meshgrid(np.arange(len(el)), np.arange(len(az)), indexing="ij")
    ch, col = ch.ravel(), col.ravel()
    return np.column_stack([np.cos(el[ch]) * np.cos(az[col]), np.cos(el[ch]) * np.sin(az[col]), np.sin(el[ch])])


def _scan_pose(row) -> dict:
    """lidar.js's vehicle pose of a stored sensor pose row (x, y, z, qw, qx, qy, qz) of a level body: yaw
    2 atan2(qz, qw), pitch and roll 0; ValueError for a tilted one."""
    x, y, z, qw, qx, qy, qz = (float(v) for v in row)
    if qx != 0.0 or qy != 0.0:
        raise ValueError("a held pose of the page's LiDARs tilts the body")
    return {"x": x, "y": y, "z": z, "yaw": 2.0 * math.atan2(qz, qw), "pitch": 0.0, "roll": 0.0}


def page_scan(soup: dict, preset: str, poses, oracle, batch: int = 100) -> list[dict]:
    """lidar.js scan without noise (sensors_ref.mjs 'scan') of the preset with its mount at 0 at each stored sensor pose
    (x, y, z, qw, qx, qy, qz), on soup, batch poses per request: per pose {beams, count, misses, near, origin, beam
    int32, range float32, tri int32, element, cls}, the element and class of each kept return's triangle."""
    out = []
    poses = [list(p) for p in poses]
    pos_b64 = _b64(soup["positions"], "<f4")
    for k in range(0, len(poses), batch):
        req = {"fn": "scan", "positions_b64": pos_b64, "preset": preset, "zero_mount": True,
               "poses": [_scan_pose(p) for p in poses[k:k + batch]]}
        resp = oracle("sensors_ref.mjs", req)
        for r in resp["results"]:
            tri = _unb64(r["tri_b64"], "<i4")
            out.append({"beams": int(r["beams"]), "count": int(r["count"]), "misses": int(r["misses"]),
                        "near": int(r["near"]), "origin": [float(v) for v in r["origin"]],
                        "beam": _unb64(r["beam_b64"], "<i4"), "range": _unb64(r["range_b64"], "<f4"), "tri": tri,
                        "element": soup["element"][tri], "cls": soup["cls"][tri],
                        "lidar_sha256": resp.get("lidar_sha256")})
    return out


def lidar_agreement(sweeps, scans, table, k_of_beam=None) -> dict:
    """The agreement of RTX's stored sweeps with the page's scans at the same poses (design 8.10): each RTX hit
    (hit and class not -1) paired with the beam nearest to its direction in the sensor frame, within half a step in
    elevation (no elevation test for one channel, the largest offset reported) and in azimuth (wrapped round for a
    full turn, not for a sector); joined on the beam with the page's kept returns. Shares over the beams that both
    hit, pooled over the sweeps: element_share, range_share (of the element-agreeing beams, within LIDAR_RANGE_TOL_M)
    and class_share, with each sweep's minimum; counts of RTX-only, page-only (and page-only nearer than RTX_NEAR_M),
    unpaired hits, duplicate pairings and pairings off the stored channel and column; the element disagreements by
    RTX's and the page's class ('<rtx>><page>') and, with k_of_beam (the render frame of each beam within its sweep),
    the beams that both hit and the element disagreements by frame."""
    el_t = np.asarray(table["elevations_deg"], np.float64)
    az_t = np.asarray(table["azimuths_deg"], np.float64)
    nch, ncol = len(el_t), len(az_t)
    d_el = (el_t[1] - el_t[0]) if nch > 1 else None
    d_az = az_t[1] - az_t[0]
    tot = {k: 0 for k in ("both", "element_agree", "range_within", "class_agree", "rtx_only", "page_only",
                          "page_only_near", "unpaired", "duplicates", "off_stored", "rtx_hits", "class_minus_one")}
    max_el_off = 0.0
    per = {"element_share": [], "range_share": [], "class_share": []}
    by_class, by_frame, both_frame = {}, {}, {}
    kb = None if k_of_beam is None else np.asarray(k_of_beam, np.int64)
    for sw, sc in zip(sweeps, scans, strict=True):
        hit = np.asarray(sw["hit"], bool)
        cls = np.asarray(sw["cls"], np.int64)
        tot["class_minus_one"] += int((hit & (cls == -1)).sum())
        use = hit & (cls != -1)
        p = np.asarray(sw["points"], np.float32).astype(np.float64)[use]
        rng = np.asarray(sw["ranges"], np.float64)[use]
        el = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
        az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
        if nch > 1:
            c = np.abs(el[:, None] - el_t[None, :]).argmin(axis=1)
            ok_el = np.abs(el - el_t[c]) <= d_el / 2
        else:
            c = np.zeros(len(el), np.int64)
            ok_el = np.ones(len(el), bool)
            if len(el):
                max_el_off = max(max_el_off, float(np.abs(el - el_t[0]).max()))
        if table.get("full_turn"):
            diff = (az[:, None] - az_t[None, :] + 180.0) % 360.0 - 180.0
        else:
            diff = az[:, None] - az_t[None, :]
        a = np.abs(diff).argmin(axis=1)
        ok_az = np.abs(diff[np.arange(len(a)), a]) <= d_az / 2
        paired = ok_el & ok_az
        tot["unpaired"] += int((~paired).sum())
        beam = (c * ncol + a)[paired]
        stored = (np.asarray(sw["channel"], np.int64) * ncol + np.asarray(sw["column"], np.int64))[use][paired]
        tot["off_stored"] += int((beam != stored).sum())
        uniq, counts = np.unique(beam, return_counts=True)
        tot["duplicates"] += int((counts > 1).sum())
        tot["rtx_hits"] += int(use.sum())
        r_el = np.asarray(sw["element"], np.int64)[use][paired]
        r_cls = cls[use][paired]
        r_rng = rng[paired]
        pb = np.asarray(sc["beam"], np.int64)
        p_rng = np.asarray(sc["range"], np.float32).astype(np.float64)
        p_el = np.asarray(sc["element"], np.int64)
        p_cls = np.asarray(sc["cls"], np.int64)
        both_r = np.isin(beam, pb)
        idx = np.searchsorted(pb, beam[both_r]) if len(pb) else np.zeros(0, np.int64)
        both = int(both_r.sum())
        el_ok = r_el[both_r] == p_el[idx]
        within = np.abs(r_rng[both_r][el_ok] - p_rng[idx][el_ok]) <= LIDAR_RANGE_TOL_M
        cls_ok = r_cls[both_r] == p_cls[idx]
        page_only = ~np.isin(pb, beam)
        bad = ~el_ok
        for rc, pc in zip(r_cls[both_r][bad], p_cls[idx][bad]):
            key = f"{int(rc)}>{int(pc)}"
            by_class[key] = by_class.get(key, 0) + 1
        if kb is not None:
            for k_, b_ in ((both_frame, beam[both_r]), (by_frame, beam[both_r][bad])):
                for k in kb[b_]:
                    k_[str(int(k))] = k_.get(str(int(k)), 0) + 1
        tot["both"] += both
        tot["element_agree"] += int(el_ok.sum())
        tot["range_within"] += int(within.sum())
        tot["class_agree"] += int(cls_ok.sum())
        tot["rtx_only"] += int((~both_r).sum())
        tot["page_only"] += int(page_only.sum())
        tot["page_only_near"] += int((page_only & (p_rng < RTX_NEAR_M)).sum())
        if both:
            per["element_share"].append(float(el_ok.sum()) / both)
            per["class_share"].append(float(cls_ok.sum()) / both)
        if el_ok.sum():
            per["range_share"].append(float(within.sum()) / float(el_ok.sum()))
    out = dict(tot)
    out["sweeps"] = len(sweeps)
    out["element_share"] = tot["element_agree"] / tot["both"] if tot["both"] else None
    out["range_share"] = tot["range_within"] / tot["element_agree"] if tot["element_agree"] else None
    out["class_share"] = tot["class_agree"] / tot["both"] if tot["both"] else None
    out["sweep_min"] = {k: (min(v) if v else None) for k, v in per.items()}
    out["max_el_off_deg"] = max_el_off
    out["element_disagree_by_class"] = dict(sorted(by_class.items(), key=lambda kv: -kv[1])[:12])
    if kb is not None:
        out["element_disagree_by_frame"] = dict(sorted(by_frame.items()))
        out["both_by_frame"] = dict(sorted(both_frame.items()))
    return out


# ------------------------------------------------------------------------------------- the carry-over group

CAMEL = {"ground_status": "groundStatus", "ground_free": "groundFree", "ground_may_move": "groundMayMove",
         "sphere_clear": "sphereClear", "sphere_in_envelope": "sphereInEnvelope", "sphere_free": "sphereFree",
         "sphere_may_move": "sphereMayMove", "clamp_to_envelope": "clampToEnvelope", "floor_top": "floorTop",
         "floor_exists": "floorExists"}
DRONE_KEYS = ("fwd", "back", "left", "right", "up", "down", "yawLeft", "yawRight", "gimbalUp", "gimbalDown")
DTS = (0.016, 0.05, 0.1, 0.25, math.nan)


def node_draw(d: dict) -> dict:
    """A scene draw as vehicles_ref.mjs takes it."""
    return {"requested": d["requested"], "mixed": d["mixed"], "seeds": d["seeds"],
            "clutter": {"density": d["clutter_density"]}}


def query_calls(world, seed: int, n: int) -> list:
    """n calls cycling over every public method of the world, near its boxes, slab edges, holes and seams, at random
    points, with the radii left out, given, 0 or None, storey indices off the storeys and the drone's path on and off
    (test_collision's query_calls)."""
    rng = np.random.default_rng(seed)
    s = world.summary()
    boxes, slabs = s["boxes"], s["slabs"]
    n_storeys = len(world.storeys)
    lo, hi = (world.bounds["min"], world.bounds["max"]) if world.bounds else ([-10.0] * 3, [60.0] * 3)

    def near_point():
        pick = rng.random()
        if pick < 0.4 and boxes:
            b = boxes[int(rng.integers(len(boxes)))]
            _, _, _, cx, cy, ux, uy, a, bb, z0, z1 = b
            lu, lv = rng.uniform(-1.4, 1.4) * a, rng.uniform(-1.4, 1.4) * bb
            return float(cx + lu * ux - lv * uy), float(cy + lu * uy + lv * ux), float(rng.uniform(z0 - 0.6, z1 + 0.6))
        if pick < 0.8 and slabs:
            sl = slabs[int(rng.integers(len(slabs)))]
            x0, y0, x1, y1, _ = sl["edges"][int(rng.integers(len(sl["edges"])))]
            t, off = rng.random(), rng.uniform(-0.45, 0.45)
            dx, dy = x1 - x0, y1 - y0
            length = math.hypot(dx, dy) or 1.0
            z = sl["z1"] + rng.uniform(-0.2, 0.8) if rng.random() < 0.7 else rng.uniform(sl["z0"] - 0.5, sl["z1"] + 0.5)
            return float(x0 + t * dx - off * dy / length), float(y0 + t * dy + off * dx / length), float(z)
        return (float(rng.uniform(lo[0] - 3, hi[0] + 3)), float(rng.uniform(lo[1] - 3, hi[1] + 3)),
                float(rng.uniform(lo[2] - 3, hi[2] + 3)))

    def storey():
        if rng.random() < 0.85:
            return int(rng.integers(n_storeys))
        return [-1, n_storeys, 2.4, -0.4, 1.5][int(rng.integers(5))]

    def radius(default):
        r = rng.random()
        if r < 0.5:
            return []
        if r < 0.8:
            return [default]
        return [[0.0, None, 0.6, 0.31, -1.0][int(rng.integers(5))]]

    calls = []
    methods = list(CAMEL)
    for i in range(n):
        m = methods[i % len(methods)]
        x, y, z = near_point()
        if m in ("ground_status", "ground_free"):
            calls.append((m, [x, y, storey(), *radius(0.30)]))
        elif m == "ground_may_move":
            step = rng.uniform(0.01, 0.6)
            ang = rng.uniform(-math.pi, math.pi)
            calls.append((m, [x, y, float(x + step * math.cos(ang)), float(y + step * math.sin(ang)), storey(),
                              *radius(0.30)]))
        elif m in ("sphere_clear", "sphere_in_envelope", "sphere_free"):
            calls.append((m, [x, y, z, *radius(0.35)]))
        elif m == "sphere_may_move":
            d = rng.normal(size=3) * rng.uniform(0.01, 0.4)
            args = [x, y, z, float(x + d[0]), float(y + d[1]), float(z + d[2])]
            r = rng.random()
            if r < 0.3:
                pass
            elif r < 0.6:
                args.append(0.35)
            else:
                args += [[0.35, 0.0, None][int(rng.integers(3))], bool(rng.random() < 0.5)]
            calls.append((m, args))
        elif m == "clamp_to_envelope":
            calls.append((m, [float(rng.uniform(lo[0] - 30, hi[0] + 30)), float(rng.uniform(lo[1] - 30, hi[1] + 30)),
                              float(rng.uniform(lo[2] - 10, hi[2] + 30)), *radius(0.35)]))
        else:
            calls.append((m, [storey()]))
    return calls


def _scene_json(package: str) -> str:
    return paths.check_allowed(os.path.join(package, "scene.json"))


def check_collision(src: Sources) -> list[dict]:
    content = src.tour("robot_browser")
    _need(content, "browser", "the collision port")
    draw = content["meta"]["scene_draw"]
    world = collision.build_world(src.package, draw, "browser")
    calls = query_calls(world, SEED, src.n_queries * len(CAMEL))
    results, head = [], None
    for k in range(0, len(calls), 5000):
        batch = calls[k:k + 5000]
        ref = src.oracle()("vehicles_ref.mjs", {"fn": "calls", "package": _scene_json(src.package),
                                                "draw": node_draw(draw),
                                                "calls": [[CAMEL[m], _enc(list(a))] for m, a in batch]})
        head = head or {k2: ref.get(k2) for k2 in ("node", "vehicles_sha256")}
        results += ref["results"]
    got = [getattr(world, m)(*a) for m, a in calls]
    bad = [j for j, (g, w) in enumerate(zip(got, results, strict=True)) if not same(g, w)]
    counts = {}
    for m, _ in calls:
        counts[m] = counts.get(m, 0) + 1
    numbers = {"calls": len(calls), "per_method": counts, "differ": len(bad), "oracle": head}
    if bad:
        numbers["first_difference"] = {"method": calls[bad[0]][0], "python": repr(got[bad[0]]),
                                       "node": repr(results[bad[0]])}
    return [check("the collision port against vehicles.js in the check draw's browser world", not bad, numbers,
                  {"equal": "bitwise", "queries_per_method": src.n_queries}, SOURCE + "; vehicles.js CollisionWorld")]


def check_tracker(src: Sources) -> list[dict]:
    content = src.tour("robot_browser")
    _need(content, "browser", "the robot's tracker")
    grid, start, goals, seed = src.tracker_inputs(content)
    prof = profiles.profile("robot", "browser")
    ref = frozen.load("robot").run_tour(grid, start, goals, seed)
    got = GT.run_ground_tour(grid, start, goals, seed, prof)
    diff = same_result(ref, got)
    meta = content["meta"]
    inputs_match = None
    if meta.get("goals") is not None and meta.get("start") is not None:
        inputs_match = ([float(v) for v in got["start"]] == [float(v) for v in meta["start"]]
                        and [g["id"] for g in goals] == [g["id"] for g in meta["goals"]])
    numbers = {"goals": len(goals), "steps": int(len(got["commands"])), "captured": int(got["totals"]["captured"]),
               "difference": diff, "inputs_match_the_tour": inputs_match}
    return [check("the robot's tracker against robot.py on the robot's browser tour's goals", diff is None
                  and inputs_match is not False, numbers, {"equal": "bitwise"}, SOURCE + "; robot.py run_tour")]


def _script(keys: tuple, n: int, seed: int) -> list:
    """n steps of [keys, dt]: key sets held for 5 to 60 steps, forward held most of the time (test_vehicles)."""
    rng = np.random.default_rng(seed)
    steps = []
    while len(steps) < n:
        held = {k: bool(rng.random() < 0.3) for k in keys}
        held["fwd"] = bool(rng.random() < 0.75)
        dt = DTS[int(rng.integers(len(DTS)))] if rng.random() < 0.3 else 0.05
        for _ in range(int(rng.integers(5, 61))):
            steps.append([dict(held), dt])
    return steps[:n]


def check_drone_keys(src: Sources) -> list[dict]:
    content = src.tour("drone_browser")
    _need(content, "browser", "the key-driven drone")
    draw = content["meta"]["scene_draw"]
    world = collision.build_world(src.package, draw, "browser")
    start = src.scene_start()
    k = int(start.get("storey") or 0)
    pose = {"x": start["x"], "y": start["y"], "z": world.floor_top(k) + 1.6, "yaw": 1.0}
    steps = _script(DRONE_KEYS, src.n_steps, SEED)
    veh = vehicles.Drone(pose["x"], pose["y"], pose["z"], pose["yaw"])
    got = []
    for keys, dt in steps:
        r = veh.step(keys, dt, world)
        veh.camera(world)
        got.append([veh.x, veh.y, veh.z, veh.yaw, veh.vx, veh.vy, veh.vz, veh.wz, veh.gimbal, r["bumped"], r["stuck"]])
    run = {"vehicle": "drone", "pose": pose, "steps": [[keys, _enc(dt)] for keys, dt in steps]}
    ref = src.oracle()("vehicles_ref.mjs", {"fn": "drive", "package": _scene_json(src.package),
                                            "draw": node_draw(draw), "runs": [run]})["results"][0]
    bad = [s for s, (g, w) in enumerate(zip(got, ref, strict=True)) if not same(g, w)]
    numbers = {"steps": len(got), "differ": len(bad), "bumped": sum(1 for g in got if g[-2]),
               "stuck": sum(1 for g in got if g[-1]), "first_difference": bad[0] if bad else None}
    return [check("the key-driven drone against vehicles.js in the check draw's browser world", not bad, numbers,
                  {"equal": "bitwise", "steps": src.n_steps}, SOURCE + "; vehicles.js Drone")]


def _rows_equal(ref_rows, arr) -> int:
    """The rows of arr that differ from the oracle's rows (bitwise, NaN equal to NaN)."""
    a = np.asarray(arr, np.float64).reshape(len(ref_rows), -1)
    return sum(1 for r, g in zip(ref_rows, a) if not same([float(v) for v in r], [float(v) for v in g]))


def check_browser_records(src: Sources) -> list[dict]:
    """The IMU and odometry records of both browser tours against lidar.js imuFrom and sensors.js Odometry in node on
    the same calls and seeds, bitwise; one row per record."""
    tours = ("robot_browser", "drone_browser")
    contents = {name: src.tour(name) for name in tours}
    for c in contents.values():
        _need(c, "browser", "the browser tours' IMU and odometry records")
    out = []
    for name in tours:
        out += guarded(f"the IMU record of {TOUR_WORDS[name]} against lidar.js imuFrom", _imu_record_row, src, name,
                       contents[name])
        out += guarded(f"the odometry record of {TOUR_WORDS[name]} against sensors.js Odometry", _odometry_record_row,
                       src, name, contents[name])
    return out


def _imu_record_row(src, name, content) -> list[dict]:
    meta = content["meta"]
    rec = src.record(name, "imu")
    n = int(math.floor(float(meta["duration_s"]) * 10 + 1e-9))
    prev = imu._browser_pose(content, 0.0)
    calls = []
    for k in range(1, n + 1):
        cur = imu._browser_pose(content, k / 10)
        calls.append([prev, cur, imu.BROWSER_DT, None])
        prev = cur
    ref = src.oracle()("sensors_ref.mjs", {"fn": "imuFrom", "seed": jsnum.seed_for(int(meta["seed"]), "imu_browser"),
                                           "calls": _enc(calls)})["results"]
    bad = (_rows_equal([r["accel"] for r in ref], rec["arrays"]["accel"])
           + _rows_equal([r["gyro"] for r in ref], rec["arrays"]["gyro"])) if len(ref) == n else n
    ok = bad == 0 and len(ref) == n and n > 0
    return [check(f"the IMU record of {TOUR_WORDS[name]} against lidar.js imuFrom", ok,
                  {"readings": n, "differ": int(bad)}, {"equal": "bitwise"}, SOURCE + "; lidar.js imuFrom")]


def _odometry_record_row(src, name, content) -> list[dict]:
    meta, a = content["meta"], content["arrays"]
    rec = src.record(name, "odometry")
    odo_seed = jsnum.seed_for(int(meta["seed"]), "odometry_browser")
    if meta["vehicle"] == "robot":
        x0, y0, psi0 = (float(v) for v in meta["start"])
        dt = float(meta["profile"]["dt"])
        ops = [["reset", x0, y0, psi0]] + [["ground", float(v), float(w), dt] for v, w in a["cmd"]]
        ref = src.oracle()("sensors_ref.mjs", {"fn": "odometry", "seed": odo_seed, "ops": _enc(ops)})["results"]
        want = np.column_stack([rec["arrays"][k] for k in ("x", "y", "yaw", "dist")])
        bad = _rows_equal([r[:4] for r in ref], want) if len(ref) == len(want) else len(want)
        scale_bias = same([ref[0][4], ref[0][5]], [rec["meta"]["scale"], rec["meta"]["bias"]])
        ok = bad == 0 and scale_bias and len(want) > 1
        numbers = {"ops": len(ops), "differ": int(bad), "scale_and_bias_equal": scale_bias}
    else:
        p = a["p"]
        ops = [["reset", 0.0, 0.0, 0.0]] + [["path", jsmath.js_hypot_n(float(p[k, 0] - p[k - 1, 0]),
                                                                      float(p[k, 1] - p[k - 1, 1]),
                                                                      float(p[k, 2] - p[k - 1, 2]))]
                                            for k in range(1, len(p))]
        ref = src.oracle()("sensors_ref.mjs", {"fn": "odometry", "seed": odo_seed, "ops": _enc(ops)})["results"]
        dist = np.asarray(rec["arrays"]["dist"], np.float64)
        bad = _rows_equal([[r[3]] for r in ref], dist) if len(ref) == len(dist) else len(dist)
        ok = bad == 0 and len(dist) > 1
        numbers = {"ops": len(ops), "differ": int(bad)}
    return [check(f"the odometry record of {TOUR_WORDS[name]} against sensors.js Odometry", ok, numbers,
                  {"equal": "bitwise"}, SOURCE + "; sensors.js Odometry")]


def _held_poses(frames: dict, sensor: str, n_sweeps: int, per: int) -> list:
    rows = np.asarray(frames[f"{sensor}_pose"], np.float64)
    poses = []
    for i in range(n_sweeps):
        block = rows[i * per:(i + 1) * per]
        if len(block) != per or not np.all(block == block[0]):
            raise ValueError(f"the frames of sweep {i} of {SENSOR_WORDS.get(sensor, sensor)} do not hold one pose")
        poses.append(block[0])
    return poses


def _run_tour_match(src, rec: dict, tour: str):
    """Whether the run was made from the tour's present files (run.json's 'trajectory'), None when it names none."""
    names = rec.get("trajectory")
    if not names:
        return None
    return dict(names) == src.tour_hashes(tour)


def _frame_of_beam(prof: dict, table: dict, step_hz: int) -> np.ndarray:
    """The render frame within its sweep of each beam (channel-major), by the tick of its column (sensor_out's rule)."""
    rate = int(round(float(prof["rate_hz"])))
    ticks = int(round(360 / float(prof["h_res_deg"])))
    col = lidar_model.tick_of_column(prof, np.arange(len(table["azimuths_deg"]), dtype=np.int64))
    k = ((2 * col + 1) * int(step_hz)) // (2 * rate * ticks)
    return np.tile(k, len(table["elevations_deg"]))


def check_lidar_page(src: Sources) -> list[dict]:
    """The RTX LiDARs of the browser tours' hold runs against lidar.js scan without noise at the same held poses, on
    the page's triangle list: one row per LiDAR, the shares pooled over its sweeps (lidar_agreement), and beside each,
    reported without a limit, the same agreement for the data's labels after the tie rule (_lidar_tie_row, the M4
    addendum of 12 Dec 2026); two rows per LiDAR."""
    contents = {tour: src.tour(tour) for tour, _ in src.lidar_runs}
    for c in contents.values():
        _need(c, "browser", "the page's LiDARs against RTX")
    out = []
    for tour, sensors in src.lidar_runs:
        for s in sensors:
            name = f"{SENSOR_WORDS[s]} of {TOUR_WORDS[tour]}'s hold run against lidar.js scan"
            kept = {}
            out += guarded(name, _lidar_page_row, src, tour, contents[tour], s, name, kept)
            tied = (f"the labels of {SENSOR_WORDS[s]} of {TOUR_WORDS[tour]}'s hold run after the tie rule against "
                    "lidar.js scan")
            out += guarded(tied, _lidar_tie_row, src, tour, s, tied, kept)
    return out


def _lidar_tie_row(src, tour, s, name, kept) -> list[dict]:
    """Reported, without a limit (the M4 addendum of 12 Dec 2026): the hold run's returns with the labels of its tie
    run by the tie rule (tie_rule.merge_returns) against the page's scans that the row before made (kept), by
    lidar_agreement."""
    if "scans" not in kept:
        raise ValueError("the page's scans of the hold run were not made, since the row against lidar.js failed")
    folder = src.run(BROWSER_VARIANT, tour, "flat-hold")
    tie = src.run(BROWSER_VARIANT, tour, "tie-hold")
    merged, relabelled = [], 0
    for i in range(kept["n"]):
        m, changed = tie_rule.merge_returns(paths.load_npz(os.path.join(folder, "lidar", s, f"{i}.npz")),
                                            paths.load_npz(os.path.join(tie, "lidar", s, f"{i}.npz")))
        merged.append(m)
        relabelled += int(changed.sum())
    agg = lidar_agreement(merged, kept["scans"], kept["table"], k_of_beam=kept["k_of_beam"])
    numbers = {"element_share": agg["element_share"], "range_share": agg["range_share"],
               "class_share": agg["class_share"], "returns_relabelled": relabelled,
               "element_share_before_the_tie_rule": kept["element_share"],
               **{k: v for k, v in agg.items() if k not in ("element_share", "range_share", "class_share")},
               "tie_run_json_sha256": paths.sha256(paths.read_bytes(os.path.join(tie, "run.json")))}
    return [check(name, None, numbers, None, SOURCE + "; the tie rule (tie_rule), reported (the M4 addendum, "
                                                      "12 Dec 2026)")]


def _lidar_page_row(src, tour, content, s, name, kept=None) -> list[dict]:
    folder = src.run(BROWSER_VARIANT, tour, "flat-hold")
    rec = _run_record(folder)
    if rec.get("placement") != "held_pose":
        raise ValueError(f"the hold run of {TOUR_WORDS[tour]} is not placed with held poses")
    soup = src.soup(content["meta"]["scene_draw"])
    frames = paths.load_npz(os.path.join(folder, "frames.npz"))
    oracle = src.oracle()
    prof = lidar_model.load(s)
    n = int(rec["sweeps"][s])
    per = int(rec["step_hz"]) // int(round(float(prof["rate_hz"])))
    poses = _held_poses(frames, s, n, per)
    table = page_table(s, oracle)
    mine = lidar_model.beam_table(prof)
    same_table = (np.allclose(table["elevations_deg"], mine["elevations_deg"], rtol=0, atol=1e-9)
                  and np.allclose(table["azimuths_deg"], mine["azimuths_deg"], rtol=0, atol=1e-9))
    sweeps = [paths.load_npz(os.path.join(folder, "lidar", s, f"{i}.npz")) for i in range(n)]
    scans = page_scan(soup, s, poses, oracle)
    origin_off = max((float(np.abs(np.asarray(sc["origin"]) - np.asarray(p[:3])).max()) for sc, p in zip(scans, poses)),
                     default=None)
    k_of_beam = _frame_of_beam(prof, table, int(rec["step_hz"]))
    agg = lidar_agreement(sweeps, scans, table, k_of_beam=k_of_beam)
    if kept is not None:
        kept.update(scans=scans, table=table, k_of_beam=k_of_beam, n=n, element_share=agg["element_share"])
    match = _run_tour_match(src, rec, tour)
    ok = (same_table and n > 0 and match is not False and agg["element_share"] is not None
          and agg["element_share"] >= LIDAR_ELEMENT_MIN and agg["range_share"] is not None
          and agg["range_share"] >= LIDAR_RANGE_MIN)
    numbers = {"element_share": agg["element_share"], "range_share": agg["range_share"],
               "class_share_reported": agg["class_share"], **{k: v for k, v in agg.items()
                                                             if k not in ("element_share", "range_share",
                                                                          "class_share")},
               "table_equal": same_table, "origin_off_m": origin_off, "run_made_from_this_tour": match,
               "page_triangles": int(len(soup["element"]))}
    return [check(name, ok, numbers, {"element_share_min": LIDAR_ELEMENT_MIN, "range_share_min": LIDAR_RANGE_MIN,
                                      "range_tol_m": LIDAR_RANGE_TOL_M, "class_share": "reported",
                                      "pooled": "all sweeps"},
                  SOURCE + "; lidar.js scan on the page's triangle list")]


def _decoded(arr: dict, maps: dict, path_value: dict) -> tuple:
    return (encode.encode_semantic(arr["sem"], maps["semantic"]),
            encode.encode_instance(arr["inst"], maps["instance"], path_value))


def _pose_equal(a: dict, b: dict) -> bool:
    keys = ("x", "y", "z", "yaw_deg", "pitch_deg", "roll_deg")
    return all(float(a[k]) == float(b[k]) for k in keys) and (a.get("h") is None) == (b.get("h") is None)


def _m3_key(folder: str, draw: str, pose: dict) -> str | None:
    combo = draw.split("_")[0]
    for key in sorted(os.listdir(paths.check_allowed(folder))):
        if not key.startswith(combo + "_f"):
            continue
        meta = _json(os.path.join(folder, key, "meta.json"))
        if _pose_equal(meta["pose"], pose):
            return key
    return None


def _stored_pose_frames(src, variant, tour, colour_mode, flat_mode, content, path_value, m3_variant):
    """({goal index: row}, the number of goals) at the tour's stored drone poses: each row {sample, key,
    class_pixels_differ, instance_pixels_differ, inset_depth_equal, hdr, hdr_fails, flat_depth_equal, ok}."""
    meta = content["meta"]
    goals = meta.get("goals") or []
    colour = src.run(variant, tour, f"colour-{colour_mode}")
    flat = src.run(variant, tour, f"flat-{flat_mode}")
    rec = _run_record(colour)
    m3 = src.m3_folder(rec["dataset"], m3_variant)
    rows = {}
    for i in range(int(rec["samples"])):
        cam = os.path.join(colour, "camera", str(i))
        cm = _json(os.path.join(cam, "meta.json"))
        g = next((k for k, gl in enumerate(goals) if float(gl["arrival_t"]) == float(cm["t"])
                  and _pose_equal(gl["pose"], cm["pose"])), None)
        if g is None or g in rows:
            continue
        key = _m3_key(m3, rec["draw"], cm["pose"])
        row = {"sample": i, "key": key}
        rows[g] = row
        if key is None:
            row["ok"] = False
            continue
        ref = os.path.join(m3, key)
        a, b = paths.load_npz(os.path.join(cam, "raw.npz")), paths.load_npz(os.path.join(ref, "raw.npz"))
        da = _decoded(a, _json(os.path.join(cam, "labels.json")), path_value)
        db = _decoded(b, _json(os.path.join(ref, "labels.json")), path_value)
        row["class_pixels_differ"] = int(np.sum(da[0] != db[0]))
        row["instance_pixels_differ"] = int(np.sum(da[1] != db[1]))
        row["inset_depth_equal"] = np.asarray(a["depth"]).tobytes() == np.asarray(b["depth"]).tobytes()
        h_tour = paths.decode_npy(paths.read_bytes(os.path.join(cam, "hdr.npy")), "hdr.npy")
        h_m3 = paths.decode_npy(paths.read_bytes(os.path.join(ref, "hdr.npy")), "hdr.npy")
        row["hdr"] = render_frames.hdr_repeat(h_m3, h_tour)
        row["hdr_fails"] = render_frames.hdr_difference(h_m3, h_tour)
        fj = _json(os.path.join(flat, "camera", str(i), "flat.json"))
        fd = paths.load_npz(os.path.join(flat, "camera", str(i), "labels.npz"))["depth"]
        m3_flat = paths.decode_npy(paths.read_bytes(os.path.join(ref, "depth_flat.npy")), "depth_flat.npy")
        row["flat_sample_equal"] = (fj.get("t"), fj.get("pose")) == (cm.get("t"), cm.get("pose"))
        row["flat_depth_equal"] = np.asarray(fd).tobytes() == np.asarray(m3_flat).tobytes()
        row["ok"] = (row["class_pixels_differ"] == 0 and row["instance_pixels_differ"] == 0 and row["hdr_fails"] is None
                     and row["flat_depth_equal"] and row["flat_sample_equal"])
    return rows, len(goals)


def check_stored_poses(src: Sources) -> list[dict]:
    """At each stored drone pose of the drone's browser tour: the colour-static run's labels equal M3's inset raw
    labels (decoded), its HDR meets M3's repeat rule with M3's HDR as the reference, and the flat-hold run's depth
    equals M3's flat depth bitwise; M3's comparison of those frames with the browser is reported beside them."""
    content = src.tour("drone_browser")
    _need(content, "browser", "the stored drone poses against M3")
    rec = _run_record(src.run(BROWSER_VARIANT, "drone_browser", "colour-static"))
    path_value = src.draw(rec["dataset"], rec["draw"], BROWSER_VARIANT)["path_value"]
    rows, n_goals = _stored_pose_frames(src, BROWSER_VARIANT, "drone_browser", "static", "hold", content, path_value,
                                        BROWSER_VARIANT)
    try:
        verdicts = {f["key"]: {"passes": f.get("passes"), "fails_on": f.get("fails_on")}
                    for f in src.m3_report(rec["dataset"], BROWSER_VARIANT)}
    except (OSError, ValueError, KeyError) as e:
        verdicts = {"not_read": str(e)}
    match = _run_tour_match(src, rec, "drone_browser")
    numbers = {"stored_poses": n_goals, "compared": len(rows), "frames": {str(g): r for g, r in sorted(rows.items())},
               "m3_browser_comparison_reported": {r["key"]: verdicts.get(r["key"]) for r in rows.values()
                                                  if r.get("key")},
               "run_made_from_this_tour": match}
    ok = n_goals > 0 and len(rows) == n_goals and all(r.get("ok") for r in rows.values()) and match is not False
    return [check("the drone's browser tour at its stored poses against M3's renders", ok, numbers,
                  {"poses": "every stored pose", "labels": "equal, decoded, bitwise",
                   "hdr": "M3's repeat rule, M3 the reference", "flat_depth": "equal, bitwise"},
                  SOURCE + "; M3's carry-over renders and their browser comparison")]


def check_stored_poses_device(src: Sources) -> list[dict]:
    """Reported beside the carry-over check: the drone's device tour at the same stored poses against M3's full
    renders (labels, HDR rule and flat depth), its colour-moving and flat-moving runs, with whether both runs were
    made from the tour's present files."""
    content = src.tour("drone_device")
    _need(content, "device", "the drone's device tour at the stored poses")
    rec = _run_record(src.run(DEVICE_VARIANT, "drone_device", "colour-moving"))
    flat = _run_record(src.run(DEVICE_VARIANT, "drone_device", "flat-moving"))
    match = all(_run_tour_match(src, r, "drone_device") is not False for r in (rec, flat))
    path_value = src.draw(rec["dataset"], rec["draw"], DEVICE_VARIANT)["path_value"]
    rows, n_goals = _stored_pose_frames(src, DEVICE_VARIANT, "drone_device", "moving", "moving", content, path_value,
                                        DEVICE_VARIANT)
    return [check("the drone's device tour at its stored poses against M3's full renders", None,
                  {"stored_poses": n_goals, "compared": len(rows),
                   "all_equal_within_the_rules": bool(rows) and all(r.get("ok") for r in rows.values()),
                   "run_made_from_this_tour": match,
                   "frames": {str(g): r for g, r in sorted(rows.items())}}, None,
                  SOURCE + "; reported beside the carry-over check of the browser tour")]


# --------------------------------------------------------------------------------------- the validation group

def _camera_frames_equal(fa: str, fb: str, path_value: dict) -> dict:
    a, b = paths.load_npz(os.path.join(fa, "labels.npz")), paths.load_npz(os.path.join(fb, "labels.npz"))
    da = _decoded(a, _json(os.path.join(fa, "labels.json")), path_value)
    db = _decoded(b, _json(os.path.join(fb, "labels.json")), path_value)
    return {"class": int(np.sum(da[0] != db[0])), "instance": int(np.sum(da[1] != db[1])),
            "depth_equal": np.asarray(a["depth"]).tobytes() == np.asarray(b["depth"]).tobytes(),
            "raw_equal": (np.array_equal(a["sem"], b["sem"]) and np.array_equal(a["inst"], b["inst"]))}


def _d455_equal(fa: str, fb: str, i: int, path_value: dict) -> dict:
    a = paths.load_npz(os.path.join(fa, "d455", f"{i}.npz"))
    b = paths.load_npz(os.path.join(fb, "d455", f"{i}.npz"))
    da = _decoded(a, _json(os.path.join(fa, "d455", f"{i}.json")), path_value)
    db = _decoded(b, _json(os.path.join(fb, "d455", f"{i}.json")), path_value)
    return {"class": int(np.sum(da[0] != db[0])), "instance": int(np.sum(da[1] != db[1])),
            "depth_equal": np.asarray(a["depth"]).tobytes() == np.asarray(b["depth"]).tobytes()}


def check_moving_static(src: Sources) -> list[dict]:
    """The flat-moving against the flat-static run of each device tour: the camera's and the D455's class, instance and
    depth images equal, decoded and bitwise, sample by sample (the same times and poses); one row per tour, and one
    row per tour for its tie runs by the same rule (the M4 addendum of 12 Dec 2026)."""
    contents = {tour: src.tour(tour) for tour in src.run_tours}
    for c in contents.values():
        _need(c, "device", "the moving against the static flat runs")
    out = []
    for pass_ in replay.LABEL_PASSES:
        for tour in src.run_tours:
            name = f"the moving against the static {pass_} run of {TOUR_WORDS[tour]}"
            out += guarded(name, _moving_static_row, src, tour, name, pass_)
    return out


def _moving_static_row(src, tour, name, pass_="flat") -> list[dict]:
    mov, sta = src.run(DEVICE_VARIANT, tour, f"{pass_}-moving"), src.run(DEVICE_VARIANT, tour, f"{pass_}-static")
    rm, rs = _run_record(mov), _run_record(sta)
    pv = src.draw(rm["dataset"], rm["draw"], DEVICE_VARIANT)["path_value"]
    frames_differ, raw_equal, same_sample, in_window = [], 0, True, 0
    window_s = (int(rm["frames"]) / int(rm["step_hz"])) if rm.get("step_hz") and rm.get("frames") else 0.0
    for i in range(int(rm["samples"])):
        fa, fb = os.path.join(mov, "camera", str(i)), os.path.join(sta, "camera", str(i))
        ja, jb = _json(os.path.join(fa, f"{pass_}.json")), _json(os.path.join(fb, f"{pass_}.json"))
        same_sample &= (ja.get("t"), ja.get("pose")) == (jb.get("t"), jb.get("pose"))
        in_window += int(float(ja.get("t", 0.0)) < window_s)
        r = _camera_frames_equal(fa, fb, pv)
        raw_equal += int(r["raw_equal"])
        if r["class"] or r["instance"] or not r["depth_equal"]:
            frames_differ.append(i)
    d455_differ = []
    for i in range(int(rm.get("d455") or 0)):
        r = _d455_equal(mov, sta, i, pv)
        if r["class"] or r["instance"] or not r["depth_equal"]:
            d455_differ.append(i)
    n = int(rm["samples"])
    numbers = {"camera_frames": n, "camera_frames_differ": len(frames_differ), "d455_frames": int(rm.get("d455") or 0),
               "d455_frames_differ": len(d455_differ),
               "same_samples": bool(same_sample) and n == int(rs["samples"]) and int(rm.get("d455") or 0) == int(
                   rs.get("d455") or 0),
               "raw_ids_equal_frames_reported": raw_equal,
               "samples_while_the_lidar_frames_ran_reported": in_window,
               "first_differing": (frames_differ + d455_differ)[:5]}
    ok = n > 0 and not frames_differ and not d455_differ and numbers["same_samples"]
    return [check(name, ok, numbers, {"class_instance_depth": "equal, decoded, bitwise", "cameras": "camera and D455"},
                  SOURCE + "; design 8.10's moving replay against the static renders")]


def _log_so3(r):
    c = min(1.0, max(-1.0, (np.trace(r) - 1.0) / 2.0))
    th = math.acos(c)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2.0
    return w if th < 1e-12 else w * th / math.sin(th)


def _differences(content, prof, t, h=1e-4):
    """The specific force and body rates at the IMU mount by central differences of trajectory.evaluate (Task 8)."""
    mount = np.asarray(prof["mounts"]["imu"], float)
    rows = [trajectory.evaluate(content, t + d) for d in (-h, 0.0, h)]
    rs = [trajectory._matrix(r["q"]) for r in rows]
    pos = [r["p"] + rr @ mount for r, rr in zip(rows, rs)]
    acc = (pos[2] - 2 * pos[1] + pos[0]) / (h * h)
    f_b = rs[1].T @ (acc + np.array([0.0, 0.0, prof["gravity"]]))
    return f_b, _log_so3(rs[0].T @ rs[2]) / (2 * h)


def check_imu_differences(src: Sources) -> list[dict]:
    """The device IMU without noise against central differences of each device tour: every step middle of the robot's,
    every 0.01 s of the drone's, within 1e-3 m/s^2 and 1e-4 rad/s (Task 8); one row per tour."""
    contents = {tour: src.tour(tour) for tour in src.device_tours}
    for c in contents.values():
        _need(c, "device", "the IMU against central differences")
    out = []
    for tour in src.device_tours:
        name = f"the IMU of {TOUR_WORDS[tour]} without noise against central differences"
        out += guarded(name, _imu_row, contents[tour], name)
    return out


def _imu_row(content, name) -> list[dict]:
    meta = content["meta"]
    prof = profiles.profile(meta["vehicle"], "device")
    dur = float(meta["duration_s"])
    if meta["vehicle"] == "robot":
        dt = float(prof["dt"])
        times = [(k + 0.5) * dt for k in range(int(round(dur / dt)))]
    else:
        times = list(np.arange(0.01, dur - 0.01, 0.01))
    accel, gyro = imu.device_exact(content, prof, times)
    ea = eg = 0.0
    for k, t in enumerate(times):
        f_b, w_b = _differences(content, prof, float(t))
        ea, eg = max(ea, float(np.abs(accel[k] - f_b).max())), max(eg, float(np.abs(gyro[k] - w_b).max()))
    return [check(name, len(times) > 0 and ea <= 1e-3 and eg <= 1e-4,
                  {"times": len(times), "max_accel_err": ea, "max_gyro_err": eg},
                  {"accel_m_s2": 1e-3, "gyro_rad_s": 1e-4}, SOURCE + "; Task 8")]


def _robot_limits(content, prof) -> dict:
    a = content["arrays"]
    cmd, start = a["cmd"], tuple(float(v) for v in content["meta"]["start"])
    starts = GT.step_starts(cmd, start, prof)
    n = int(round(len(cmd) * prof["dt"] * 1000))
    rows = [GT.pose_at(cmd, start, k / 1000, prof, starts) for k in range(n + 1)]
    v = np.array([r["v"] for r in rows])
    w = np.array([r["w"] for r in rows])
    acc = np.array([r["a"] for r in rows])
    alpha = np.array([r["alpha"] for r in rows])
    wheel = max(float(np.abs(x).max()) for x in GT.wheel_speeds(v, w, prof))
    got = {"v_min": float(v.min()), "v": float(v.max()), "w": float(np.abs(w).max()), "a": float(np.abs(acc).max()),
           "alpha": float(np.abs(alpha).max()), "wheel_speed": wheel, "points": len(rows)}
    lim = {"v": prof["v_max"], "w": prof["w_max"], "a": prof["a_max"], "alpha": prof["alpha_max"],
           "wheel_speed": GT.wheel_limit(prof)}
    ok = got["v_min"] >= 0 and all(got[k] <= lim[k] + 1e-12 for k in lim)
    return {"ok": ok, "got": got, "limits": lim, "slack": 1e-12}


def _drone_limits(content, prof) -> dict:
    ctx = trajectory._drone_ctx(content["arrays"], content["meta"])
    g = float(prof["gravity"])
    got = {"v_h": 0.0, "v_v": 0.0, "a_h": 0.0, "a_v": 0.0, "yaw_rate_deg": 0.0, "tilt_deg": 0.0,
           "thrust_per_weight": 0.0, "gimbal_rate_deg": 0.0, "gimbal_out_of_range": 0, "points": 0}
    for leg, gim in zip(ctx["legs"], content["arrays"]["gimbal"]):
        t = np.append(np.arange(0.0, leg.duration, 0.001), leg.duration)
        v, acc = D.position(leg, t, 1), D.position(leg, t, 2)
        got["points"] += len(t)
        got["v_h"] = max(got["v_h"], float(np.hypot(v[:, 0], v[:, 1]).max()))
        got["v_v"] = max(got["v_v"], float(np.abs(v[:, 2]).max()))
        got["a_h"] = max(got["a_h"], float(np.hypot(acc[:, 0], acc[:, 1]).max()))
        got["a_v"] = max(got["a_v"], float(np.abs(acc[:, 2]).max()))
        got["yaw_rate_deg"] = max(got["yaw_rate_deg"], float(np.degrees(np.abs(D.yaw(leg, t, 1)).max())))
        f = np.linalg.norm(acc + np.array([0.0, 0.0, g]), axis=1)
        got["tilt_deg"] = max(got["tilt_deg"], float(np.degrees(np.arccos(np.clip((acc[:, 2] + g) / f, -1, 1))).max()))
        got["thrust_per_weight"] = max(got["thrust_per_weight"], float((f / g).max()))
        p0, p1 = float(gim[0]), float(gim[1])
        lo, hi = prof["gimbal_deg"]
        got["gimbal_out_of_range"] += int(not (lo <= p0 <= hi and lo <= p1 <= hi))
        if leg.duration > 0:
            got["gimbal_rate_deg"] = max(got["gimbal_rate_deg"], abs(p1 - p0) / leg.duration)
    flights = content["meta"].get("flights") or []
    durations = [sum(ctx["legs"][i].duration for i in fl) for fl in flights]
    got["longest_flight_s"] = max(durations) if durations else 0.0
    lim = {"v_h": prof["v_h"], "v_v": prof["v_v"], "a_h": prof["a_h"], "a_v": prof["a_v"],
           "yaw_rate_deg": prof["yaw_rate_deg"], "gimbal_rate_deg": prof["gimbal_rate_deg"]}
    ok = all(got[k] <= lim[k] + 1e-9 for k in lim) and got["gimbal_out_of_range"] == 0
    if prof["attitude"] == "flat":
        lim.update(tilt_deg=prof["tilt_max_deg"], thrust_per_weight=prof["thrust_per_weight_max"])
        ok = ok and got["tilt_deg"] <= lim["tilt_deg"] + 1e-9 and got["thrust_per_weight"] <= lim[
            "thrust_per_weight"] + 1e-12
    if prof.get("flight_time_s") is not None:
        lim["longest_flight_s"] = prof["flight_time_s"]
        ok = ok and got["longest_flight_s"] <= prof["flight_time_s"]
    return {"ok": ok, "got": got, "limits": lim, "slack": {"kinematic": 1e-9, "thrust": 1e-12}}


def check_limits(src: Sources) -> list[dict]:
    """Every limit of each device tour on a 1 ms grid, with the slack of Tasks 5 and 6's tests; one row per tour."""
    contents = {tour: src.tour(tour) for tour in src.device_tours}
    for c in contents.values():
        _need(c, "device", "the tours' limits")
    out = []
    for tour in src.device_tours:
        name = f"every limit of {TOUR_WORDS[tour]} on a 1 ms grid"
        out += guarded(name, _limits_row, contents[tour], name)
    return out


def _limits_row(content, name) -> list[dict]:
    prof = profiles.profile(content["meta"]["vehicle"], "device")
    r = _robot_limits(content, prof) if content["meta"]["vehicle"] == "robot" else _drone_limits(content, prof)
    return [check(name, r["ok"] and r["got"]["points"] > 0, r["got"], {"limits": r["limits"], "slack": r["slack"]},
                  SOURCE + "; Tasks 5 and 6")]


def check_payload_mounts(src: Sources) -> list[dict]:
    """profiles.payload_check and mount_check of each vehicle (design 8.11); one row per vehicle."""
    out = []
    for vehicle in profiles.VEHICLES:
        name = f"the {vehicle}'s payload, power and mounts"
        out += guarded(name, _payload_row, vehicle, name)
    return out


def _payload_row(vehicle, name) -> list[dict]:
    pay = profiles.payload_check(vehicle)
    mounts = profiles.mount_check(vehicle)
    return [check(name, bool(pay["within"]) and not mounts,
                  {**{k: pay[k] for k in ("mass_kg", "power_w", "limit_kg", "power_limit_w")},
                   "mount_problems": mounts}, {"payload": "within", "mounts": "no problem"}, SOURCE + "; design 8.11")]


def check_lidar_beams(src: Sources) -> list[dict]:
    """Every stored sweep of each device LiDAR (src.device_lidars, each required) against its beam table
    (probe_lidar.check_beams: every beam a hit or a miss, every hit within 0.01 deg of its channel's elevation and its
    column's azimuth); one row per LiDAR over the flat runs, and from the M4 addendum (12 Dec 2026) one row per LiDAR
    over the tie runs by the same rule."""
    out = []
    for tie in (False, True):
        out += _lidar_beam_rows(src, tie)
    return out


def _lidar_beam_rows(src: Sources, tie: bool) -> list[dict]:
    per = {s: {"sweeps": 0, "failed": 0, "max_el_err_deg": 0.0, "max_az_err_deg": 0.0, "beams_without_return": 0,
               "duplicate_beams": 0, "runs": []} for s in src.device_lidars}
    for folder in src.run_folders():
        if not os.path.isfile(os.path.join(folder, "run.json")):
            continue
        rec = _run_record(folder)
        if rec.get("variant") != DEVICE_VARIANT or not rec.get("sweeps") or (rec.get("pass") == "tie") != tie:
            continue
        for s, n in rec["sweeps"].items():
            prof = lidar_model.load(s)
            table = lidar_model.beam_table(prof)
            p = per.setdefault(s, {"sweeps": 0, "failed": 0, "max_el_err_deg": 0.0, "max_az_err_deg": 0.0,
                                   "beams_without_return": 0, "duplicate_beams": 0, "runs": []})
            p["runs"].append(sensor_out.run_name(folder))
            for i in range(int(n)):
                sw = paths.load_npz(os.path.join(folder, "lidar", s, f"{i}.npz"))
                pts = np.asarray(sw["points"], np.float32).astype(np.float64)
                got = probe_lidar.check_beams({"x": pts[:, 0], "y": pts[:, 1], "z": pts[:, 2],
                                               "channel": sw["channel"], "column": sw["column"], "hit": sw["hit"]},
                                              table)
                nb = got["numbers"]
                p["sweeps"] += 1
                p["failed"] += int(not got["ok"])
                for k in ("max_el_err_deg", "max_az_err_deg"):
                    if math.isfinite(nb[k]):
                        p[k] = max(p[k], nb[k])
                p["beams_without_return"] += nb["beams_without_return"]
                p["duplicate_beams"] += nb["duplicate_beams"]
    where = " in the tie runs" if tie else ""
    return [check(f"every stored sweep of {SENSOR_WORDS.get(s, s)}{where} against its beam table", p["failed"] == 0
                  and p["sweeps"] > 0, p, {"angle_tol_deg": 0.01, "every_beam": "a hit or a miss",
                                           "required": "every device LiDAR"}, SOURCE + "; probe_lidar.check_beams")
            for s, p in per.items()]


def check_probe_noise(src: Sources) -> list[dict]:
    """The probe's wall returns of each device LiDAR after add_noise, pooled over src.n_noise_draws streams: each sigma
    bin with more than 500 samples within 5 % of its sigma (Task 10's rule); one row per LiDAR."""
    rec, folder = src.probe()
    addendum = src.addendum()
    out = []
    for s in src.device_lidars:
        name = f"the range noise of {SENSOR_WORDS[s]} on the probe's wall"
        out += guarded(name, _probe_noise_row, src, folder, addendum, s, name)
    return out


def _probe_noise_row(src, folder, addendum, s, name) -> list[dict]:
    prof = lidar_model.load(s)
    stored = paths.load_npz(os.path.join(folder, f"lidar_{s}.npz"))
    wall = np.asarray(stored["hit"], bool) & (np.asarray(stored["element"]) == 1)
    r = np.asarray(stored["ranges"], np.float64)
    errs, first = [], (np.zeros(0), np.zeros(0))
    for i in range(src.n_noise_draws):
        noisy = lidar_model.add_noise(stored, prof, lidar_model.noise_rng(SEED, s, i))
        kept = wall & np.asarray(noisy["hit"], bool)
        e = np.asarray(noisy["ranges"], np.float64)[kept] - r[kept]
        errs.append((r[kept], e))
        if i == 0:
            first = (r[kept], e)
    rr = np.concatenate([x[0] for x in errs]) if errs else np.zeros(0)
    ee = np.concatenate([x[1] for x in errs]) if errs else np.zeros(0)
    bins, ok, lo = [], True, 0.0
    for up_to, sigma in prof["sigma"]:
        hi = math.inf if up_to is None else up_to
        sel = (rr > lo + 0.1) & (rr <= hi - 0.1) & (rr < prof["range_max_m"] - 1.0)
        b = {"up_to_m": up_to, "sigma_m": sigma, "samples": int(sel.sum())}
        if sel.sum() > 500:
            b["ratio"] = float(np.std(ee[sel]) / sigma)
            ok = ok and abs(b["ratio"] - 1) <= 0.05
            f_sel = (first[0] > lo + 0.1) & (first[0] <= hi - 0.1) & (first[0] < prof["range_max_m"] - 1.0)
            b["first_stream_ratio_reported"] = float(np.std(first[1][f_sel]) / sigma) if f_sel.sum() > 1 else None
        else:
            b["checked"] = False
        bins.append(b)
        lo = hi
    checked = sum(1 for b in bins if "ratio" in b)
    return [check(name, ok and checked > 0,
                  {"wall_hits": int(wall.sum()), "draws": src.n_noise_draws, "bins_checked": checked, "bins": bins,
                   "addendum_sha256": addendum.get("sha256"),
                   "addendum_names_the_pinned_record": addendum.get("record_sha256") == replay.PROBE_SHA256},
                  {"per_bin": "within 5 % of sigma", "samples_min": 500}, SOURCE + f"; probe run {replay.PROBE_RUN}; Task 10")]


def check_d455(src: Sources) -> list[dict]:
    rec, folder = src.probe()
    depth = paths.decode_npy(paths.read_bytes(os.path.join(folder, "d455_depth.npy")), "d455_depth.npy")
    prof = profiles.SENSORS["d455"]
    wall = np.isfinite(depth) & (np.abs(depth.astype(np.float64) - 4.0) <= 1e-3)

    def ratio(i):
        noisy = depth_cam.apply(depth, prof, depth_cam.rng(SEED, i)).astype(np.float64)
        e = noisy[wall] - depth.astype(np.float64)[wall]
        return math.sqrt(float(np.mean(e * e))) / (4.0 * 0.02)

    first = ratio(0)
    others = [ratio(i) for i in range(1, src.n_d455_frames)]
    numbers = {"wall_pixels": int(wall.sum()), "rms_ratio": first,
               "ratio_range_reported": [min([first] + others), max([first] + others)], "frames": src.n_d455_frames}
    return [check("the D455's depth error on the probe's wall at 4 m", wall.sum() > 0 and abs(first - 1) <= 0.05,
                  numbers, {"rms": "within 5 % of 2 % of 4 m"}, SOURCE + f"; probe run {replay.PROBE_RUN}; Task 13")]


def check_imu_noise(src: Sources) -> list[dict]:
    """Both device IMUs' white noise at 0.05 s and bias floor (Task 8's test_device_noise_statistics), within 10 %;
    one row per vehicle."""
    out = []
    for vehicle in profiles.VEHICLES:
        name = f"the {vehicle}'s IMU noise and bias floor"
        out += guarded(name, _imu_noise_row, vehicle, name)
    return out


def _imu_noise_row(vehicle, name) -> list[dict]:
    cfg = profiles.profile(vehicle, "device")["imu"]
    rows, ok = {}, True
    for part, nd, bi in (("accel", cfg["accel_nd"], cfg["accel_bi"]), ("gyro", cfg["gyro_nd"], cfg["gyro_bi"])):
        g = np.random.default_rng([5, 0 if vehicle == "robot" else 1])
        noise, _ = imu.device_noise(int(2 * 3600 * 200), 200.0, nd, bi, g)
        adev = imu.allan_deviation(noise, 1.0 / 200.0, [0.05])[0]
        white = [float(x) for x in np.atleast_1d(adev * math.sqrt(0.05) / nd)]
        tau = 2.0 * nd * nd / (bi * bi)
        n = int(math.ceil(100 * tau * 10.0))
        slow, _ = imu.device_noise(n, 10.0, nd, bi, np.random.default_rng([6, 0 if vehicle == "robot" else 1]))
        floor = math.sqrt(np.mean(imu.allan_deviation(slow, 0.1, [tau])[0] ** 2)) / bi
        rows[f"{part}_white_ratio"] = white
        rows[f"{part}_floor_ratio"] = float(floor)
        ok = ok and all(abs(w - 1) <= 0.10 for w in white) and abs(floor - 1) <= 0.10
    return [check(name, ok, rows, {"ratio": "within 10 %"}, SOURCE + "; Task 8's noise statistics")]


def check_auto_exposure(src: Sources) -> list[dict]:
    exp = profiles.SENSORS["exposure"]
    nums, ok = {}, True
    mask = np.ones((20, 30), bool)
    errs = []
    for y in (0.18, 0.02, 0.9, 3.0):
        lum = np.full((20, 30), y)
        scale = 0.18 / auto_exposure.log_average(lum, mask)
        after = auto_exposure.log_average(lum * scale, mask)
        errs.append(abs(after - (0.18 + 1e-6 * (1 - 0.18 / (y + 1e-6)))))
    nums["uniform_key_err"] = max(errs)
    ok &= nums["uniform_key_err"] <= 1e-12
    lum = np.full((10, 10), 0.3)
    lum[:3] = 500.0
    m = np.ones((10, 10), bool)
    m[:3] = False
    nums["sky_left_out_err"] = abs(auto_exposure.log_average(lum, m) - (0.3 + 1e-6))
    ok &= nums["sky_left_out_err"] <= 1e-12
    el = 40.0
    sunlit = auto_exposure.sunlit_scale(el)
    key_y = 0.18 / sunlit
    m4 = np.ones((4, 4), bool)
    nums["sunlit_meter_err"] = abs(auto_exposure.metered_scale(np.full((4, 4), key_y), m4, el, exp)
                                   / (0.18 / (key_y + 1e-6)) - 1)
    dark = auto_exposure.metered_scale(np.full((4, 4), key_y / 2 ** 14), m4, el, exp)
    bright = auto_exposure.metered_scale(np.full((4, 4), key_y * 2 ** 3), m4, el, exp)
    nums["clamps_exact"] = bool(dark == sunlit * 2 ** 12.737 and bright == sunlit * 2 ** -2)
    ok &= nums["sunlit_meter_err"] <= 1e-12 and nums["clamps_exact"]
    tau = exp["tau_s"]
    sm = auto_exposure.smooth([1.0, 2.0, 2.0], [0.0, tau, 2 * tau], tau)
    nums["step_response_err"] = max(abs(math.log2(sm[1]) - (1 - math.exp(-1))),
                                    abs(math.log2(sm[2]) - (1 - math.exp(-1) + (1 - math.exp(-1)) * math.exp(-1))))
    ok &= sm[0] == 1.0 and nums["step_response_err"] <= 1e-9
    el = 50.0
    sunlit = auto_exposure.sunlit_scale(el)
    s = auto_exposure.split(sunlit, el, exp)
    dim = auto_exposure.split(sunlit * 2 ** 9, el, exp)
    darker = auto_exposure.split(sunlit * 2 ** 12.737, el, exp)
    nums["split_ev100_err"] = abs(s["ev100"] - math.log2(16 ** 2 * 100))
    nums["split_values"] = {"sunlit": s, "nine_stops_down": dim, "darkest": darker}
    nums["split_time_err"] = abs(s["t_s"] - 4 / 2 ** s["ev100"])
    ok &= (nums["split_ev100_err"] <= 1e-12 and s["f_number"] == 2.0 and s["iso"] == 100.0
           and nums["split_time_err"] <= 1e-18 and dim["t_s"] == exp["t_max_s"] and 100.0 < dim["iso"] < 3200.0
           and darker["t_s"] == exp["t_max_s"] and darker["iso"] == 3200.0)
    el = 40.0
    nums["sunlit_scale_err"] = abs(auto_exposure.sunlit_scale(el) - math.pi / (
        look.sun_intensity(el) * auto_exposure.luminance(np.array(look.sun_colour(el)))))
    ok &= nums["sunlit_scale_err"] <= 1e-15
    g = np.random.default_rng(2)
    hdr = np.concatenate([g.uniform(0, 2, (36, 64, 3)), np.ones((36, 64, 1))], axis=2).astype(np.float32)
    sem = np.full((36, 64), 3, np.int32)
    sem[:6] = labels.SKY
    depth = g.uniform(1, 30, (36, 64))
    pose = {"x": 1.0, "y": 2.0, "z": 1.43, "h": 1.43, "yaw_deg": 30.0, "pitch_deg": 5.0, "roll_deg": 0.0}
    record = {"pose": pose, "exposure": 0.9, "sun": {"sun_elevation": 35.0, "sun_azimuth": 120.0}}
    got = auto_exposure.expose(hdr, sem, depth, record["exposure"], record)
    want = encode.post_rgb(hdr, sem, depth, pose, 35.0, 120.0, 0.9)
    nums["expose_equals_encode"] = bool(got.dtype == np.uint8 and np.array_equal(got, want))
    g = np.random.default_rng(3)
    lum = g.uniform(0.01, 2, (40, 40))
    mask = g.random((40, 40)) > 0.2
    a = auto_exposure.metered_scale(lum, mask, 30.0, exp)
    nums["repeats"] = bool(a == auto_exposure.metered_scale(lum.copy(), mask.copy(), 30.0, exp)
                           and auto_exposure.smooth([a, 2 * a], [0.0, 0.1], 0.5)
                           == auto_exposure.smooth([a, 2 * a], [0.0, 0.1], 0.5))
    ok &= nums["expose_equals_encode"] and nums["repeats"]
    return [check("auto exposure on synthetic scenes of known luminance", bool(ok), nums,
                  {"key": "0.18 within 1e-12", "step_response": "within 1e-9", "clamps": "exact"},
                  SOURCE + "; Task 14")]


def _track_m() -> float:
    """The device robot's effective track: the wheel separation times the skid-steer multiplier (odometry.py)."""
    wheel = profiles.profile("robot", "device")["wheel"]
    return float(wheel["separation"]) * float(wheel["multiplier"])


def _odo_params(scale=1.0, dd=0.0, tf=1.0, kappa=0.0, track=None):
    return {"scale": scale, "diameter_diff": dd, "track_factor": tf, "kappa_m": kappa,
            "track_m": track if track is not None else _track_m()}


def check_odometry(src: Sources) -> list[dict]:
    dev = profiles.profile("robot", "device")
    b = _track_m()
    out = []

    def straight(length, n):
        return np.full(n, length / n), np.full(n, length / n)

    def turn(angle, m):
        t = b * (angle / m) / 2
        return np.full(m, -t), np.full(m, t)

    rng = np.random.default_rng(0)
    worst = 0.0
    for dd in (0.0045, -0.0045):
        for tf in (1.05, 0.95):
            p = _odo_params(1.01, dd, tf, track=b)
            ds, dyaw = odometry.device_increments(*straight(10.0, 4000), p, rng)
            worst = max(worst, abs(math.fsum(ds) - 1.01 * 10) / (1.01 * 10),
                        abs(math.fsum(dyaw) - 1.01 * dd * 10 / b) / abs(1.01 * dd * 10 / b))
            ds, dyaw = odometry.device_increments(*turn(math.pi / 2, 2000), p, rng)
            want = 1.01 * dd * tf * b * math.pi / 8
            worst = max(worst, abs(math.fsum(dyaw) - tf * 1.01 * math.pi / 2) / (tf * 1.01 * math.pi / 2),
                        abs(math.fsum(ds) - want) / abs(want))
    out.append(check("the device odometry's straight and turn identities", worst <= 1e-12,
                     {"max_relative_err": worst}, {"relative": 1e-12}, SOURCE + "; Task 9"))
    out += guarded("the device odometry gains no error while the robot stands", lambda: [_odometry_standing(dev)])
    kappa = dev["odometry"]["kappa_m"]
    rng = np.random.default_rng(9)
    ratios = {}
    for step in (0.00125, 0.0025, 0.005):
        n = int(round(10.0 / step))
        for tf in ((1.0, 0.85, 1.15) if step == 0.0025 else (1.0,)):
            heads, travels = [], []
            for _ in range(4000):
                ds, dyaw = odometry.device_increments(*straight(10.0, n), _odo_params(tf=tf, kappa=kappa, track=b), rng)
                heads.append(np.sum(dyaw))
                travels.append(np.sum(ds))
            ratios[f"heading_step_{step}_tf_{tf}"] = float(np.var(heads) / (2 * kappa * 10 / b ** 2))
            if tf == 1.0:
                ratios[f"travel_step_{step}"] = float(np.var(travels) / (kappa * 10 / 2))
    for tf in (0.85, 1.0, 1.15):
        heads = [np.sum(odometry.device_increments(*turn(math.pi / 2, 400), _odo_params(tf=tf, kappa=kappa, track=b),
                                                   rng)[1]) for _ in range(4000)]
        ratios[f"turn_tf_{tf}"] = float(np.var(heads) / (kappa * tf * math.pi / (2 * b)))
    out.append(check("the device odometry's random error grows with travel", all(abs(r - 1) <= 0.10
                                                                                  for r in ratios.values()),
                     ratios, {"variance_ratio": "within 10 %"}, SOURCE + "; Task 9"))
    rec = {}
    ok = True
    for dd, tf in ((0.00045, 1.005), (-0.00045, 0.995)):
        u = odometry.umbmark(_odo_params(dd=dd, tf=tf, kappa=1.0, scale=1.3, track=b))
        k_ratio = (u["track_factor_rec"] - 1) / (tf - 1)
        d_ratio = u["diameter_diff_rec"] / dd
        keys = set(u) >= {"cw", "ccw", "e_max", "a", "gamma", "track_factor_rec", "diameter_diff_rec"}
        yaw_ok = all(-math.pi < u[run]["yaw"] <= math.pi for run in ("cw", "ccw"))
        e_ok = u["e_max"] == max(math.hypot(u[r]["x"], u[r]["y"]) for r in ("cw", "ccw"))
        rec[f"dd_{dd}_tf_{tf}"] = {"track_factor_ratio": k_ratio, "diameter_diff_ratio": d_ratio, "keys": keys,
                                   "end_yaw_wrapped": yaw_ok, "e_max_is_the_larger_end": e_ok}
        ok = ok and abs(k_ratio - 1) <= 0.05 and abs(d_ratio - 1) <= 0.05 and keys and yaw_ok and e_ok
    base = odometry.umbmark(_odo_params(dd=0.00045, tf=1.005, track=b))
    scaled = odometry.umbmark(_odo_params(dd=0.00045, tf=1.005, track=b), scale=1.01)
    k_scaled = (scaled["track_factor_rec"] - 1) / (1.01 * 1.005 - 1)
    rec["scale_argument"] = {"e_max_differs": scaled["e_max"] != base["e_max"], "track_factor_ratio": k_scaled}
    ok = ok and scaled["e_max"] != base["e_max"] and abs(k_scaled - 1) <= 0.05
    out.append(check("the square test recovers small errors", ok, rec, {"recovered": "within 5 %"},
                     SOURCE + "; Task 9; Borenstein and Feng (1996)"))
    return out


class _FlatWorld:
    """A stand-in world of three storeys, each one square floor slab (Task 9's synthetic input)."""

    def __init__(self):
        self.storeys = [{"floor_top": 0.0}, {"floor_top": 3.0}, {"floor_top": 6.0}]
        self.ring = [(-50.0, -50.0), (50.0, -50.0), (50.0, 50.0), (-50.0, 50.0)]

    def floor_top(self, k):
        return self.storeys[k]["floor_top"]

    def floor_slabs(self, k):
        return [(self.ring, [[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]])] if k == 1 else [(self.ring, [])]


def _odometry_standing(dev) -> dict:
    cmds = [(min(0.3, 0.025 * (k + 1)), 0.0) for k in range(160)]
    cmds += [(max(0.0, 0.3 - 0.025 * (k + 1)), 0.0) for k in range(12)]
    cmds += [(0.0, 0.0)] * 1200
    cmds += [(0.0, min(0.5, 0.1 * (k + 1))) for k in range(20)]
    cmds += [(0.0, max(0.0, 0.5 - 0.1 * (k + 1))) for k in range(5)]
    cmds += [(min(0.2, 0.025 * (k + 1)), 0.0) for k in range(60)] + [(max(0.0, 0.2 - 0.025 * (k + 1)), 0.0)
                                                                      for k in range(8)]
    res = {"start": [1.0, 1.0, 0.0], "commands": np.array(cmds, float), "goals": [], "script_sha256": None}
    meta = {"tour": "odo", "seed": 1, "inputs": {}, "dataset": "synthetic", "draw": "d0"}
    content = trajectory.from_ground(res, (1.0, 1.0, 0.0), dev, meta, _FlatWorld(), 1)
    rec = odometry.device_record(content, dev, 5)
    a = rec["arrays"]
    wheel = content["arrays"]["wheel"]
    still = [k for k in range(1, len(wheel)) if np.all(wheel[k - 1] == 0.0) and np.all(wheel[k] == 0.0)]
    moved = sum(1 for k in still for key in ("x", "y", "yaw", "pos_err") if a[key][k] != a[key][k - 1])
    m = rec["meta"]
    drawn = m["scale"] != 1.0 and m["diameter_diff"] != 0.0 and m["track_factor"] != 1.0 and m["kappa_m"] > 0
    return check("the device odometry gains no error while the robot stands", moved == 0 and drawn
                 and len(still) >= 1200 * 10 - 20, {"standing_samples": len(still), "changes": moved,
                                                     "errors_drawn": drawn}, {"changes": 0}, SOURCE + "; Task 9")


MANDOW_CHI = (("asphalt", 0.6949), ("asphalt", 0.7112), ("asphalt", 0.7612), ("smooth concrete", 0.7098),
              ("smooth concrete", 0.7053), ("smooth concrete", 0.7460))
MANDOW_SOURCE = ("Mandow, A., Martinez, J. L., Morales, J., Blanco, J. L., Garcia-Cerezo, A., Gonzalez, J. (2007), "
                 "Experimental kinematics for wheeled skid-steer mobile robots, IROS 2007; the Pioneer 3-AT's "
                 "factory value 1.5")


def _square_row(name, params, scale=1.0, source=SOURCE + "; Borenstein and Feng (1996)"):
    u = odometry.umbmark(params, scale=scale)
    numbers = {"e_max_m": u["e_max"], "cw_end_x_m": u["cw"]["x"], "cw_end_y_m": u["cw"]["y"],
               "ccw_end_x_m": u["ccw"]["x"], "ccw_end_y_m": u["ccw"]["y"], "diameter_diff": params["diameter_diff"],
               "track_factor": params["track_factor"], "scale": params["scale"], "scale_argument": scale,
               "cw_end": u["cw"], "ccw_end": u["ccw"]}
    return check(name, None, numbers, None, source)


def check_square_test(src: Sources) -> list[dict]:
    prof = profiles.profile("robot", "device")
    odo = prof["odometry"]
    b = _track_m()
    dd, mean = odo["diameter_sigma"], odo["track_mean"]
    out = []
    for tf in (mean + odo["track_robot_sigma"], mean - odo["track_robot_sigma"]):
        out.append(_square_row(f"the square test at one sigma of the diameter difference and of the robot's part of "
                               f"the track factor ({tf:.2f})", _odo_params(dd=dd, tf=tf, track=b)))
        out.append(_square_row(f"the square test with the robot's part of the track factor alone ({tf:.2f})",
                               _odo_params(tf=tf, track=b)))
    out.append(_square_row("the square test with one sigma of the diameter difference alone",
                           _odo_params(dd=dd, track=b)))
    for tf in (1 + odo["track_tour_sigma"], 1 - odo["track_tour_sigma"]):
        out.append(_square_row(f"the square test with a tour's part of the track factor alone ({tf:.2f})",
                               _odo_params(tf=tf, track=b)))
    name = ("the square test with the platform's drawn scale and diameter difference and the track factor drawn "
            "for the robot's device tour")

    def drawn():
        rec = src.record("robot_device", "odometry")["meta"]
        return [_square_row(name, _odo_params(scale=rec["scale"], dd=rec["diameter_diff"], tf=rec["track_factor"],
                                              track=b), scale=rec["scale"])]

    out += guarded(name, drawn)
    for surface, chi in MANDOW_CHI:
        tf = 1 / (1.5 * chi)
        out.append(_square_row(f"the square test with the track factor alone at 1 / (1.5 x {chi}) ({surface})",
                               _odo_params(tf=tf, track=b), source=SOURCE + "; " + MANDOW_SOURCE))
    return out


def _bitwise(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _strings_or_bits(a, b) -> bool:
    """Equal arrays: strings by value (their width follows the run's longest string), others bitwise."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind in "US" or b.dtype.kind in "US":
        return a.shape == b.shape and np.array_equal(a.astype(str), b.astype(str))
    return _bitwise(a, b)


def _same_sample(fa: str, fb: str, name: str) -> bool:
    ja, jb = _json(os.path.join(fa, name)), _json(os.path.join(fb, name))
    return (ja.get("t"), ja.get("pose")) == (jb.get("t"), jb.get("pose"))


def check_repeat(src: Sources) -> list[dict]:
    """The repeat runs of src.repeat_tour against the first src.repeat_samples samples of its moving runs: the flat
    pass (labels decoded, depths, LiDAR returns and frames.npz, bitwise), the colour pass (HDR within M3's repeat rule,
    the moving run the reference; inset labels and depth bitwise) and their sensor outputs (Task 19); from the M4
    addendum (12 Dec 2026) the tie pass by the flat pass's rule and the data's camera labels among the outputs
    (out/camera, bitwise); five rows."""
    tour = src.repeat_tour
    content = src.tour(tour)
    _need(content, "device", "the repeat runs")
    out = []
    name = f"the flat repeat run of {TOUR_WORDS[tour]} against the moving run's first samples"
    out += guarded(name, _flat_repeat_row, src, tour, name)
    name = f"the tie repeat run of {TOUR_WORDS[tour]} against the moving run's first samples"
    out += guarded(name, _flat_repeat_row, src, tour, name, "tie")
    name = (f"the data's camera labels among the sensor outputs of the repeat runs of {TOUR_WORDS[tour]} against "
            "those of the same samples")
    out += guarded(name, _outputs_camera_repeat, src, tour, name)
    name = f"the colour repeat run of {TOUR_WORDS[tour]} against the moving run's first samples"
    out += guarded(name, _colour_repeat_row, src, tour, name)
    name = f"the sensor outputs of the repeat runs of {TOUR_WORDS[tour]} against those of the same samples"
    out += guarded(name, _outputs_repeat, src, tour, name)
    return out


def _repeat_count_ok(src, rec) -> bool:
    return int(rec["samples"]) == int(src.repeat_samples) and rec.get("limit") in (None, int(rec["samples"]))


def _flat_repeat_row(src, tour, name, pass_="flat") -> list[dict]:
    mov, rep = src.run(DEVICE_VARIANT, tour, f"{pass_}-moving"), src.run(DEVICE_VARIANT, tour, f"{pass_}-repeat")
    rm, rr = _run_record(mov), _run_record(rep)
    pv = src.draw(rm["dataset"], rm["draw"], DEVICE_VARIANT)["path_value"]
    n = int(rr["samples"])
    cam_bad, other_sample = [], 0
    for i in range(n):
        a, b = os.path.join(rep, "camera", str(i)), os.path.join(mov, "camera", str(i))
        other_sample += int(not _same_sample(a, b, f"{pass_}.json"))
        r = _camera_frames_equal(a, b, pv)
        if r["class"] or r["instance"] or not r["depth_equal"]:
            cam_bad.append(i)
    d455_bad = []
    for i in range(int(rr.get("d455") or 0)):
        r = _d455_equal(rep, mov, i, pv)
        if r["class"] or r["instance"] or not r["depth_equal"]:
            d455_bad.append(i)
    sweeps, sweeps_bad = {}, {}
    for s_, k in (rr.get("sweeps") or {}).items():
        sweeps[s_] = int(k)
        bad = 0
        for i in range(int(k)):
            x = paths.load_npz(os.path.join(rep, "lidar", s_, f"{i}.npz"))
            y = paths.load_npz(os.path.join(mov, "lidar", s_, f"{i}.npz"))
            bad += int(not all(_bitwise(x[f], y[f]) for f in lidar_model.RETURN_ARRAYS))
        sweeps_bad[s_] = bad
    fa, fb = paths.load_npz(os.path.join(rep, "frames.npz")), paths.load_npz(os.path.join(mov, "frames.npz"))
    frames_equal = all(_bitwise(fa[k], np.asarray(fb[k])[:len(fa[k])]) for k in fa) if fa else None
    count_ok = _repeat_count_ok(src, rr)
    ok = (count_ok and other_sample == 0 and not cam_bad and not d455_bad and not any(sweeps_bad.values())
          and frames_equal is not False)
    return [check(name, ok, {"samples": n, "samples_required": int(src.repeat_samples), "limit": rr.get("limit"),
                             "other_samples": other_sample, "camera_frames_differ": len(cam_bad),
                             "d455_frames_differ": len(d455_bad), "sweeps": sweeps, "sweeps_differ": sweeps_bad,
                             "frames_prefix_equal": frames_equal},
                  {"samples": f"the first {src.repeat_samples}", "labels_depth": "equal, decoded, bitwise",
                   "lidar_returns": "equal, bitwise"},
                  SOURCE + "; design 8.10's repeat check (decided on 11 Dec 2026)")]


def _colour_repeat_row(src, tour, name) -> list[dict]:
    cmov, crep = src.run(DEVICE_VARIANT, tour, "colour-moving"), src.run(DEVICE_VARIANT, tour, "colour-repeat")
    crm, crr = _run_record(cmov), _run_record(crep)
    pv = src.draw(crm["dataset"], crm["draw"], DEVICE_VARIANT)["path_value"]
    hdr_bad, lab_bad, other_sample = [], [], 0
    for i in range(int(crr["samples"])):
        a, b = os.path.join(crep, "camera", str(i)), os.path.join(cmov, "camera", str(i))
        other_sample += int(not _same_sample(a, b, "meta.json"))
        ha = paths.decode_npy(paths.read_bytes(os.path.join(a, "hdr.npy")), "hdr.npy")
        hb = paths.decode_npy(paths.read_bytes(os.path.join(b, "hdr.npy")), "hdr.npy")
        if render_frames.hdr_difference(hb, ha) is not None:
            hdr_bad.append(i)
        ra, rb = paths.load_npz(os.path.join(a, "raw.npz")), paths.load_npz(os.path.join(b, "raw.npz"))
        da = _decoded(ra, _json(os.path.join(a, "labels.json")), pv)
        db = _decoded(rb, _json(os.path.join(b, "labels.json")), pv)
        if np.any(da[0] != db[0]) or np.any(da[1] != db[1]) or not _bitwise(ra["depth"], rb["depth"]):
            lab_bad.append(i)
    ok = _repeat_count_ok(src, crr) and other_sample == 0 and not hdr_bad and not lab_bad
    return [check(name, ok, {"samples": int(crr["samples"]), "other_samples": other_sample,
                             "hdr_outside_rule": len(hdr_bad), "labels_or_depth_differ": len(lab_bad)},
                  {"samples": f"the first {src.repeat_samples}",
                   "hdr": "M3's repeat rule, the moving run the reference", "labels_depth": "equal, bitwise"},
                  SOURCE + "; render_frames' repeat rule")]


def _file_bytes(folder, rel):
    return paths.read_bytes(os.path.join(folder, "out", rel))


def _outputs_repeat(src, tour, name) -> list[dict]:
    mov, rep = src.run(DEVICE_VARIANT, tour, "flat-moving"), src.run(DEVICE_VARIANT, tour, "flat-repeat")
    cmov, crep = src.run(DEVICE_VARIANT, tour, "colour-moving"), src.run(DEVICE_VARIANT, tour, "colour-repeat")
    rr, crr = _run_record(rep), _run_record(crep)
    bad = {}
    bad["d455"] = sum(1 for i in range(int(rr.get("d455") or 0))
                      if _file_bytes(rep, f"d455/{i}.npz") != _file_bytes(mov, f"d455/{i}.npz"))
    bad["lidar"] = {s_: sum(1 for i in range(int(k)) if _file_bytes(rep, f"lidar/{s_}/{i}.npz")
                            != _file_bytes(mov, f"lidar/{s_}/{i}.npz")) for s_, k in (rr.get("sweeps") or {}).items()}
    ra = paths.load_npz(os.path.join(rep, "out", "readouts.npz"))
    rb = paths.load_npz(os.path.join(mov, "out", "readouts.npz"))
    bad["readouts"] = [k for k in ra if k not in rb or not _strings_or_bits(ra[k], np.asarray(rb[k])[:len(ra[k])])]
    bad["exposure_png"] = sum(1 for i in range(int(crr["samples"]))
                              if _file_bytes(crep, f"exposure/{i}.png") != _file_bytes(cmov, f"exposure/{i}.png"))
    ea, eb = _json(os.path.join(crep, "out", "exposure.json")), _json(os.path.join(cmov, "out", "exposure.json"))
    fields = ("index", "t", "metered_scale", "scale", "t_s", "iso", "f_number", "ev100", "hdr_sha256", "png_sha256")
    bad["exposure_numbers"] = sum(1 for x, y in zip(ea["frames"], eb["frames"])
                                  if any(x.get(f) != y.get(f) for f in fields))
    map_equal = None
    three_d = [s_ for s_ in (rr.get("sweeps") or {}) if len(lidar_model.beam_table(lidar_model.load(s_))[
        "elevations_deg"]) > 1]
    if three_d:
        s_ = three_d[0]
        pmap = pointmap.PointMap()
        for i in range(int(rr["sweeps"][s_])):
            o = paths.load_npz(os.path.join(mov, "out", "lidar", s_, f"{i}.npz"))
            readouts.per_sweep(o, {"x": 0.0, "y": 0.0, "yaw": 0.0}, 0.0, pmap, {"radius": 0.3})
        m = pmap.to_arrays()
        got = paths.load_npz(os.path.join(rep, "out", "map.npz"))
        map_equal = _bitwise(np.asarray(m["points"]), got["points"]) and _bitwise(np.asarray(m["ids"]), got["ids"])
    ok = (_repeat_count_ok(src, rr) and _repeat_count_ok(src, crr) and bad["d455"] == 0
          and not any(bad["lidar"].values()) and not bad["readouts"] and bad["exposure_png"] == 0
          and bad["exposure_numbers"] == 0 and len(ea["frames"]) == int(crr["samples"]) and map_equal is not False)
    return [check(name, ok, {"samples": int(rr["samples"]), "differ": bad, "map_equal": map_equal},
                  {"outputs": "equal, bitwise (files; read-outs by prefix; the map rebuilt from the moving run)"},
                  SOURCE + "; Task 19")]


def check_colour_labels(src: Sources) -> list[dict]:
    """Reported, without a limit (the M4 addendum of 12 Dec 2026): on each colour run of src.planned_runs, the colour
    pass's own labels (the inset stage that the colour image shows, each frame decoded through its labels.json) against
    the data's camera labels (out/camera of the flat run that its exposure.json names, by the tie rule) and against that
    flat run's own labels, pixel by pixel; one row per colour run."""
    out = []
    for variant, tour, pass_mode in src.planned_runs:
        pass_, _, mode = pass_mode.partition("-")
        if pass_ != "colour":
            continue
        name = (f"the colour image's own labels against the data's camera labels of {TOUR_WORDS[tour]}'s colour "
                f"{mode} run")
        out += guarded(name, _colour_labels_row, src, variant, tour, mode, name)
    return out


def _colour_labels_row(src, variant, tour, mode, name) -> list[dict]:
    colour = src.run(variant, tour, f"colour-{mode}")
    rec = _run_record(colour)
    partner = _json(os.path.join(colour, "out", "exposure.json"))["partner"]
    flat = src.run(*partner.split("/"))
    pv = src.draw(rec["dataset"], rec["draw"], variant)["path_value"]
    pixels, other, per_frame = 0, 0, []
    differ = {"class": 0, "instance": 0, "flat_class": 0, "flat_instance": 0}
    for i in range(int(rec["samples"])):
        cam, fcam = os.path.join(colour, "camera", str(i)), os.path.join(flat, "camera", str(i))
        own = _decoded(paths.load_npz(os.path.join(cam, "raw.npz")), _json(os.path.join(cam, "labels.json")), pv)
        data = paths.load_npz(os.path.join(flat, "out", "camera", f"{i}.npz"))
        mine = _decoded(paths.load_npz(os.path.join(fcam, "labels.npz")), _json(os.path.join(fcam, "labels.json")), pv)
        cm, fj = _json(os.path.join(cam, "meta.json")), _json(os.path.join(fcam, "flat.json"))
        other += int((cm.get("t"), cm.get("pose")) != (fj.get("t"), fj.get("pose")))
        found = {"class": int(np.sum(own[0] != data["cls"])), "instance": int(np.sum(own[1] != data["inst"])),
                 "flat_class": int(np.sum(own[0] != mine[0])), "flat_instance": int(np.sum(own[1] != mine[1]))}
        for k, v in found.items():
            differ[k] += v
        per_frame.append(found["class"])
        pixels += int(own[0].size)
    share = {k: (v / pixels if pixels else None) for k, v in differ.items()}
    numbers = {"frames": int(rec["samples"]), "pixels": pixels, "partner": partner, "other_samples": other,
               "class_pixels_differ": differ["class"], "class_share": share["class"],
               "instance_pixels_differ": differ["instance"], "instance_share": share["instance"],
               "most_class_pixels_in_a_frame": max(per_frame, default=0),
               "frames_with_any": sum(1 for v in per_frame if v),
               "flat_class_pixels_differ": differ["flat_class"], "flat_class_share": share["flat_class"],
               "flat_instance_pixels_differ": differ["flat_instance"], "flat_instance_share": share["flat_instance"]}
    return [check(name, None, numbers, None, SOURCE + "; the tie rule (tie_rule), reported (the M4 addendum, "
                                                      "12 Dec 2026)")]


def _outputs_camera_repeat(src, tour, name) -> list[dict]:
    """The M4 addendum (12 Dec 2026): the data's camera labels among the flat repeat run's outputs (out/camera, the tie
    rule) against those of the moving run's same samples, bitwise."""
    mov, rep = src.run(DEVICE_VARIANT, tour, "flat-moving"), src.run(DEVICE_VARIANT, tour, "flat-repeat")
    rr = _run_record(rep)
    n = int(rr["samples"])
    differ = [i for i in range(n) if _file_bytes(rep, f"camera/{i}.npz") != _file_bytes(mov, f"camera/{i}.npz")]
    ok = _repeat_count_ok(src, rr) and not differ
    return [check(name, ok, {"samples": n, "camera_frames_differ": len(differ), "first_differing": differ[:5]},
                  {"samples": f"the first {src.repeat_samples}", "camera_labels": "equal, bitwise (files)"},
                  SOURCE + "; Task 19 and the M4 addendum (12 Dec 2026)")]


def check_outputs_seeds(src: Sources) -> list[dict]:
    """Every planned run of Task 18 (src.planned_runs) has its run.json and its sensor outputs (Task 19): out.json's
    counts as run.json's, its run.json's sha256, and the seeds of every stream it draws, each the tour seed's stream
    (jsnum.seed_for), the run made from the tour's present files (_run_tour_match not False: the seeds come from the
    present tour); the folders kept aside under a time suffix (src.kept_folders) are counted, never checked. The tie
    runs of the M4 addendum (12 Dec 2026), which have no outputs of their own, are left to check_tie_runs_named."""
    rows, left_out, bad = [], len(src.kept_folders()), []
    present = set()
    seeds_of = {}
    for folder in src.run_folders():
        if sensor_out.run_of(folder)["pass"] == "tie":
            continue
        if not os.path.isfile(os.path.join(folder, "run.json")):
            bad.append(f"{sensor_out.run_name(folder)}: no run.json")
            continue
        rec = _run_record(folder)
        name = sensor_out.run_name(folder)
        present.add(tuple(name.split("/")))
        out_json = os.path.join(folder, "out", "out.json")
        if not os.path.isfile(out_json):
            bad.append(f"{name}: no out.json")
            continue
        o = _json(out_json)
        c = o["counts"]
        want = set()
        if rec["pass"] == "flat":
            counts_ok = (c["camera"] == int(rec["samples"]) and c["d455"] == int(rec.get("d455") or 0)
                         and c["sweeps"] == {k: int(v) for k, v in (rec.get("sweeps") or {}).items()})
            if int(rec.get("d455") or 0):
                want.add("d455")
            want |= {f"lidar_{s_}" for s_ in (rec.get("sweeps") or {})}
        else:
            counts_ok = c["exposure"] == int(rec["samples"])
        tour = rec["tour"]
        if tour not in seeds_of:
            seeds_of[tour] = int(src.tour(tour)["meta"]["seed"])
        values_ok = all(v.get("seed") == [jsnum.seed_for(seeds_of[tour], v.get("root"))] for v in o["seeds"].values())
        seeds_ok = set(o["seeds"]) == want and values_ok
        sha_ok = o["run_json_sha256"] == paths.sha256(paths.read_bytes(os.path.join(folder, "run.json")))
        tour_ok = _run_tour_match(src, rec, tour) is not False
        rows.append({"run": name, "counts": counts_ok, "seeds": sorted(o["seeds"]), "seed_values": values_ok,
                     "run_json": sha_ok, "tour_files": tour_ok})
        if not (counts_ok and seeds_ok and sha_ok and tour_ok):
            bad.append(name)
    missing = ["/".join(r) for r in src.planned_runs if tuple(r) not in present]
    ok = not bad and not missing and bool(rows)
    return [check("every tour run has its sensor outputs with the seeds of every stream it draws", ok,
                  {"runs": len(rows), "planned": len(src.planned_runs), "missing": missing,
                   "folders_kept_aside": left_out, "failing": bad, "rows": rows},
                  {"runs": "every planned run", "seeds": "every stream drawn, the tour seed's",
                   "tour_files": "the run made from the tour's present files"},
                  SOURCE + "; Task 19")]


def check_tie_runs_named(src: Sources) -> list[dict]:
    """The M4 addendum (12 Dec 2026): every planned tie run (src.planned_tie_runs) has its run.json, is named with its
    run.json's sha256 by the out.json of its flat run (flat-<mode> of its variant and tour, whose outputs take its
    labels), and is made from the tour's present files; a tie run has no outputs of its own. One row."""
    rows, bad, present = [], [], set()
    for folder in src.run_folders():
        r = sensor_out.run_of(folder)
        if r["pass"] != "tie":
            continue
        name = sensor_out.run_name(folder)
        if not os.path.isfile(os.path.join(folder, "run.json")):
            bad.append(f"{name}: no run.json")
            continue
        present.add(tuple(name.split("/")))
        rec = _run_record(folder)
        flat_out = os.path.join(src.run(r["variant"], r["tour"], f"flat-{r['mode']}"), "out", "out.json")
        named = (_json(flat_out).get("tie") or {}) if os.path.isfile(flat_out) else {}
        named_ok = named.get("run") == name
        sha_ok = named_ok and named.get("run_json_sha256") == paths.sha256(
            paths.read_bytes(os.path.join(folder, "run.json")))
        tour_ok = _run_tour_match(src, rec, rec["tour"]) is not False
        rows.append({"run": name, "named_by_flat_run": named_ok, "run_json": sha_ok, "tour_files": tour_ok})
        if not (named_ok and sha_ok and tour_ok):
            bad.append(name)
    missing = ["/".join(r) for r in src.planned_tie_runs if tuple(r) not in present]
    ok = not bad and not missing and bool(rows)
    return [check("every tie run is named, with its run.json's sha256, by the outputs of its flat run", ok,
                  {"runs": len(rows), "planned": len(src.planned_tie_runs), "missing": missing, "failing": bad,
                   "rows": rows},
                  {"runs": "every planned tie run", "named": "by its flat run's out.json, with its run.json's sha256",
                   "tour_files": "the run made from the tour's present files"},
                  SOURCE + "; the M4 addendum (12 Dec 2026)")]


def check_tours_rebuilt(src: Sources) -> list[dict]:
    """Each check tour rebuilt in memory by tour_build.content from its recorded inputs, seed and sampling, equal to
    its files (the trajectory and its three records, byte for byte); one row per tour."""
    out = []
    for name in TOURS:
        row = f"{TOUR_WORDS[name]} rebuilt in memory against its files"
        out += guarded(row, _rebuilt_row, src, name, row)
    return out


def _rebuilt_row(src, name, row) -> list[dict]:
    c = src.rebuild(name)
    files = src.tour_files(name)
    got = {}
    npz, js = trajectory.content_bytes(c["trajectory"])
    got[f"{name}.npz"], got[f"{name}.json"] = npz, js
    for r in tour_build.RECORDS:
        npz, js = tour_build.record_bytes(c[r])
        got[f"{name}_{r}.npz"], got[f"{name}_{r}.json"] = npz, js
    differ = sorted(k for k in files if got.get(k) != files[k])
    return [check(row, not differ and len(files) == 8, {"files": len(files), "differ": len(differ),
                                                        "differing_kinds": [k.replace(name, "<tour>") for k in differ]},
                  {"equal": "bytes"}, SOURCE + "; tour_build.content")]


CHECKS = {"carry_over": (check_collision, check_tracker, check_drone_keys, check_browser_records, check_lidar_page,
                         check_stored_poses),
          "validation": (check_moving_static, check_stored_poses_device, check_imu_differences, check_limits,
                         check_payload_mounts, check_lidar_beams, check_probe_noise, check_d455, check_imu_noise,
                         check_auto_exposure, check_odometry, check_square_test, check_repeat, check_colour_labels,
                         check_outputs_seeds, check_tie_runs_named, check_tours_rebuilt)}


# --------------------------------------------------------------------------------------------- the reports

def _value(v) -> str:
    """A scalar of a report cell: floats to six significant digits, the rest as written."""
    if isinstance(v, bool) or v is None:
        return "none" if v is None else ("yes" if v else "no")
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v).replace("|", "/")


def _cell(value) -> str:
    """A report.md cell: the scalars of a dict as name value pairs, in full; lists and nested dicts are left to
    report.json; none for no value."""
    if value is None:
        return "none"
    if not isinstance(value, dict):
        return _value(value)
    items = [f"{k} {_value(v)}" for k, v in value.items() if not isinstance(v, (dict, list)) and k != "seconds"]
    nested = [k for k, v in value.items() if isinstance(v, (dict, list))]
    if nested:
        items.append("more in report.json")
    return "; ".join(items) if items else "in report.json"


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _report_md(rec: dict) -> bytes:
    if rec["group"] == "carry_over":
        about = ("The checks of this group take the tours of the browser profile and compare them with the browser's "
                 "own code, run in node, or with M3's renders.")
    else:
        about = ("The checks of this group validate the device profile. Four of them also read the browser tours: the "
                 "colour image's own labels on every colour run, the sensor outputs of every run, the tie runs named "
                 "by their flat runs' outputs and the rebuilt check tours.")
    lines = [f"# The M4 checks of the {GROUP_WORDS[rec['group']]} group", "",
             about + " Each limit was fixed in the plan before the checks ran, and a reported number has no limit.", "",
             "| Check | Result | Numbers | Limit | Source |", "|---|---|---|---|---|"]
    for c in rec["checks"]:
        lines.append(f"| {c['name']} | {c['result']} | {_cell(c['numbers'])} | {_cell(c['limit'])} | "
                     f"{_value(c['source'])} |")
    n = rec["counts"]
    passed = _count(n["pass"], "check passed", "checks passed")
    failed = _count(n["FAIL"], "check failed", "checks failed")
    reported = _count(n["reported"], "number was reported", "numbers were reported")
    lines += ["", f"{passed}, {failed} and {reported}, in {rec['seconds']} s. The full numbers of every check are in "
                  "report.json.", ""]
    return "\n".join(lines).encode("utf-8")


def _clean(value):
    """value with NaN and the infinities as None and numpy values as Python's, for report.json."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _f(value)
    return value


def run_group(name: str, src: Sources | None = None) -> dict:
    """The group's checks (CHECKS[name]) on src (Sources() by default), each that raises a FAIL with its error, and
    the reports: report.md, then report.json (last), in src.report_folder(name), which must not hold either (SystemExit
    with paths.rename_text). Returns report.json's record."""
    if name not in CHECKS:
        raise ValueError(f"no group {name!r}; the groups are {paths.joined(list(GROUPS))}")
    src = src or Sources()
    folder = src.report_folder(name)
    for f in (REPORT_MD, REPORT_JSON):
        p = os.path.join(folder, f)
        if os.path.lexists(p):
            raise SystemExit(f"{paths.shown(p)} exists: {paths.rename_text(paths.shown(p))}")
    began = time.perf_counter()
    code = paths.code_hashes(*CODE_FILES)
    checks = []
    for fn in CHECKS[name]:
        t0 = time.perf_counter()
        try:
            rows = fn(src)
        except Exception as e:                  # a check that cannot run is a FAIL with its error
            rows = [check(fn.__name__.replace("check_", "the check ").replace("_", " "), False,
                          {"error": f"{type(e).__name__}: {e}"}, {"runs": "without an error"}, SOURCE)]
        for r in rows:
            r["numbers"] = _clean(dict(r["numbers"], seconds=round(time.perf_counter() - t0, 3)))
            r["limit"] = _clean(r["limit"])
        checks += rows
    counts = {k: sum(1 for c in checks if c["result"] == k) for k in ("pass", "FAIL", "reported")}
    now = paths.code_hashes(*CODE_FILES)
    rec = {"group": name, "checks": checks, "counts": counts, "seed": SEED, "code": code,
           "code_changed": sorted(k for k in CODE_FILES if now.get(k) != code.get(k)),
           "oracle": {"calls": src._oracle.calls if src._oracle else 0,
                      "bytes": src._oracle.bytes if src._oracle else 0},
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "node": (src._oracle.heads.get("node") if src._oracle else None)},
           "frozen_browser_files": ({k: v for k, v in src._oracle.heads.items() if k != "node"}
                                    if src._oracle else {}),
           "seconds": round(time.perf_counter() - began, 3)}
    rec = _clean(rec)
    paths.make_folder(folder)
    paths.write_new(os.path.join(folder, REPORT_MD), _report_md(rec))
    paths.write_new(os.path.join(folder, REPORT_JSON), paths.json_bytes(rec))
    return rec


# ------------------------------------------------------------------------------------------------------ the CLI

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="The checks of the M4 design's section 8.10 (M4 Task 20).")
    ap.add_argument("--group", required=True, choices=GROUPS)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    """Runs a group and writes one LOG.md line with each check's result."""
    args = parse_args(argv)
    rec = run_group(args.group)
    n = rec["counts"]
    items = [f"{c['name']}: {c['result']}" for c in rec["checks"]]
    paths.log_line(f"The M4 checks of the {GROUP_WORDS[args.group]} group ran in {rec['seconds']} s: {n['pass']} "
                   f"passed, {n['FAIL']} failed and {n['reported']} were reported ({'; '.join(items)}).")
    print(f"wrote {paths.shown(os.path.join(m4_paths.m4_folder('checks', args.group), REPORT_JSON))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
