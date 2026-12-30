"""View tours, the render plan, crops and labels of the drone's Isaac views (route A, plan Tasks 4 and 5).

Plan docs/superpowers/plans/2026-12-21-drone-isaac-test.md (Tasks 4 and 5); spec
docs/superpowers/specs/2026-12-21-drone-isaac-test-design.md (design 5 and 6); ledger rulings in
.superpowers/sdd/2026-12-21-drone-isaac-test/progress.md. Project environment; only label's window adapters use the
GPU. scripts/isaac and scripts/cmp728 are imported, never edited; the base dataset is read through frame_ref only
(confirm_base_dataset first). The module writes view tours (trajectory.write: mode "xb" through paths.write_new, into
m4_paths.m4_folder("trajectories")), render plans (plan.write_plan: mode "xb", into plan.PLANS_DIR), and, for Task 5,
crops and labels under OUT_DIR (work/out/samedata/drone/isaac, mode "xb"); nothing is ever overwritten. It renders
nothing; render_list.py, post_m5.py and hlg_cut.py do that from the plan (the operational step).

Public API (plan frame = the scene's world x and y in metres):
    CAM_H_M = 1.45, VIEW_DT_S = 10.0, CAMERA_HZ = 0.1, VEHICLE = "robot", VIEW_KIND = "views"
    view_poses(episode, s) -> [{x, y, z, h, yaw_deg, pitch_deg, roll_deg, column, step}] in view order
    view_tour_content(stem, poses, draw, storey, dataset, source=None) -> {"meta", "arrays"} (in memory)
    write_view_tour(stem, poses, draw, storey, dataset, source=None) -> the stem written
    build_render_plan(name, tours, dataset) -> the path of the plan written
    code_hashes() -> {file name: first 16 hex digits of its sha256}
  Task 5 (crops and labels):
    OUT_DIR, CROP_SET = "varied", JPEG_Q = 95, MIN_SHARE = 0.5, OCC_MARGIN_M = 0.01, MAX_WINDOW_FRAMES = 64, CLASSES,
    CLASS_OF_STATE, LABEL_SEEDS = (0, 1, 2)
    slab_ids() -> the scene's slab element ids; column_prism(s, column) -> {column, element_id, corners, center, z0, z1}
    view_window(prism, pose, cam=None) -> {L, R, window, crop_window} or None (a silhouette sample behind the camera)
    prism_depth(prism, pose, rect=None, cam=None) -> (H, W) camera depth of the prism drawn alone, 0 elsewhere
    visible_share(inst, depth_m, prism_m, element_id, window, ignore=(), margin=0.01) -> {solo, visible, share}
    crops_folder(plan), labels_path(plan); crop_views(plan) -> [{code, column, window, visible_share, path, ...}]
    label(plan, device="cuda", predict=None) -> the labels document written to labels_path(plan)
    CLI: python -B scripts/samedata/dr_isaac_render.py crops --plan NAME
         python -B scripts/samedata/dr_isaac_render.py label --plan NAME [--device cuda]

Rules (spec design 5 and the plan's Global Constraints):
- A view is an entry of the episode's views, [{column, x, y, step}] in view order (run_episode's form: the views
  that the view rule counted). Its pose: x and y the view position; the camera at z = floor_top + 1.45 m (h = 1.45,
  inside the training range 1.30-1.55 m); yaw at the column centre, which is dr_world.column_centre of the storey's
  column polygon (the centre that the view rule measures from); pitch 0 and roll 0. yaw_deg is atan2 of the
  direction to the centre in degrees, in croprule.cam_matrix's convention (forward = (cos yaw, sin yaw)), wrapped to
  [-180, 180) as trajectory does.
- The episode must belong to the storey-draw: its key, draw and storey must be s's, and its fingerprint (when it
  holds one) dr_world.storey_fingerprint of s.storey; a view of a column the storey lacks is refused.
- view_poses takes run_episode's dict or a Task 3 episode file (dr_isaac._nav_episode, format
  dr_isaac.EPISODE_FORMAT): the identity at the top level and run_episode's dict, with views and fingerprint, under
  "result". In a file both levels must name s's key, draw and storey, the fingerprint is required, and the views are
  the result's.
- Names: a tour stem, a plan name and every plan frame key "<stem>-<index:04d>" name M5 folders (raw, encoded,
  crops), so write_view_tour and build_render_plan pass each through m5_paths.check_name before anything is written
  (a stem before its tour is read): a name holding a mark of paths._REFUSED or m5_paths.SAMEDATA_MARKS (such as
  real, q7, sfm, ros2, replay, kontrol) or named 'labels' is refused (ValueError naming the mark).

Builder choices (the spec leaves "tour file details for the view samples" to the builder):
- Tour vehicle (Task 0 finding in the ledger): a drone tour sample has h None, so a samedata plan gives it
  camera_storey None. A view tour therefore uses the plan's other tour vehicle, "robot", whose samples keep h, so
  every plan frame carries its storey (plan.camera_storey of z - h) and plan.build_plan checks it against the tour's
  storey. The meta's kind is VIEW_KIND ("views"), not a vehicle profile: a view tour has no exact form and no 200 Hz
  samples, only its camera samples, so trajectory.evaluate, replay.py and the M4 checks do not take it.
  plan.build_plan, render_list.py and post_m5.py read only the meta's dataset, draw, scene_draw, vehicle, storey and
  sampling (camera_hz) and the camera samples (cam_sample_t, cam_sample_pose), which keep the format's form.
- Times: sample i lies at t = i * VIEW_DT_S (10 s) and camera_hz is 1 / VIEW_DT_S, so the samples are exactly the
  format's camera times (k / camera_hz and every goal's arrival time, trajectory.camera_times). post_m5 smooths a
  tour's exposure over consecutive samples with a time constant of 0.5 s (s25_camera.meter_tour); 10 s apart the
  smoothing weight is 1 - exp(-20), so each view keeps its own metered exposure (in log2 off by exp(-20), about
  2e-9, times its step from the previous view), as a still: the views are hover poses far apart in flight time, not
  frames of a video.
- goals: one per sample, {id (the column id), status "captured", goal_pose and reached_pose (the pose), arrival_t,
  step (the episode's view step)}, the robot's goal form; a sample's column is meta["goals"][index]["id"].
- The meta also holds views {rule, dt_s, camera_h_m, source (the caller's provenance record, or None)}, the floor
  tops of the base scene, code_hashes() and the Python and numpy versions; no clock time, so the same poses give the
  same npz bytes.
- build_render_plan takes tours as stems (all their camera samples) or (stem, [index, ...]) pairs (a subset, such as
  the first two poses of the operational step). Before any work it refuses an existing plan name (a plan is written
  once); then a tour that is not a view tour, and, before the plan is written, a draw without M5 stages
  (dr_isaac.require_stages, ValueError naming the draw), so a plan never holds a draw that cannot be rendered.

Task 5 (crops and labels; spec design 5 and 6, plan Task 5):
- Inputs per plan frame (a view tour sample "<stem>-<index>"): the varied set's finished encoded folder
  m5_paths.m5_folder("encoded", plan, "varied", key): rgb.jpg (hlg_cut.py's cut), inst.png (uint16, an element's or a
  part's host element's id + 1, a page prop 935 + i, 0 none) and depth.png (uint16 mm along the optical axis, 0 none),
  the label passes' files that post_m5 merged, and meta.json (written last), which must name the plan, its sha256, the
  key, the set and the plan frame's pose, and the sha256 of inst.png and depth.png. The column is the tour's
  goals[index] id; the storey-draw is the tour's draw and storey (dr_isaac.load_storey).
- Window (croprule, as datagen_post._element_window cuts the training crops): croprule.window_of of
  croprule.silhouette_points of the column's BIM corners (storey.meta["bim_columns"], goals.targets' obb corners; centre
  = their mean) from the camera (x, y, h) in croprule's frame (heights above the floor, h = 1.45) with
  croprule.cam_matrix of the pose and the pinhole croprule.Camera() (the M5 camera, camera.INTRINSICS). Crop = the
  window clipped to the frame (croprule.cut's clip rectangle, without its grey padding or resize), cut from rgb.jpg
  read by cv2 and written as JPEG q95: arm5's crops3 rule, on which the window adapters were trained.
- Visible share = the training crop rule (datagen_math.js visibleShare, sim_render.visibility's rule, which gave every
  training crop its visible_share >= 0.5, datagen_post.MIN_SHARE): over the pixels of window and frame where the
  column's BIM prism drawn alone is hit (its obb from the floor to the storey's soffit, scene package storeys; depth
  along the optical axis at pixel centres (i + 0.5, j + 0.5), prism_depth), a pixel is hidden when inst there is
  neither the column's id + 1 nor 0 nor a slab's id + 1 (slabs never occlude) and its depth is more than
  OCC_MARGIN_M = 0.01 m nearer than the prism's; share = (prism pixels - hidden) / prism pixels, 0 without a prism
  pixel. A view counts for labelling at share >= MIN_SHARE = 0.5 (spec design 5). Builder note: the spec's gloss
  "the column's instance fills at least half of its window" cannot hold for a P0 window at pitch 0 (the window is at
  least three times the column's silhouette width), so the rule named in the spec, the training crop rule, is used.
- Window too large (the rest of the training crop rule, datagen_post.crops_for_frame): a view whose window (the
  unclipped croprule window) is over MAX_WINDOW_FRAMES = 64 frames of 1920 x 1080 in area (datagen_post.
  window_too_large, imported, the same area and threshold) is not counted and gets no crop, whatever its share; its
  reason is window_too_large (its share is still computed and recorded when the window meets the frame).
- crop_views(plan) reads the plan, every tour and every frame's meta.json and file list first (ValueError naming the
  key before anything is written: never a partial input set), then computes each view's window and share and writes
  the crop of each counted view as crops_folder(plan)/<key>.jpg once ("xb"; a crop left by an interrupted run is kept
  when its bytes are the ones cut now, else ValueError) and views.json last, the record (CROPS_FORMAT). A finished
  folder (views.json present) is read back, checked against the plan's sha256 and the crops' sha256, and not cut again.
  Each row: {code (= key), key, tour, index, draw, storey, column, element_id, window, crop_window, visible_share,
  solo_pixels, visible_pixels, counted, reason (counted, occluded, no_prism_pixels, window_too_large, out_of_frame,
  behind_camera),
  path (counted views only, else None), sha256}.
- label(plan, device) refuses an existing labels_path(plan) and a device other than CUDA (unless a stand-in predict is
  given) before any work, runs dr_twin.gpu_guard (vlm_baseline.gpu_check), crop_views, then r2_qwen3vl's three window
  adapters (seeds 0-2: RQ.patch, the processor, RQ.answer_ids, L.load_checked, RQ._predict, as dr_twin.cmd_label) on
  the counted views only, and dr_twin.fuse_labels per tour (one tour = one flown episode on one storey-draw) against
  the storey truth (dr_isaac's goals.targets states mapped by CLASS_OF_STATE: concrete dokulmus, formwork kalipta,
  starter_bars filiz; a state outside it has no truth), over the storey's columns. The document (LABELS_FORMAT) holds
  the per-tour fusion, a pooled summary, the probabilities per seed, the adapters and their checks, the GPU check and
  the code hashes; it is written once. predict(seed, rows) -> {code: [p per CLASSES]} is the stand-in hook for tests.
  The labels are in-domain (the adapters were fine-tuned on Isaac renders of this building) and, on formwork_deck
  storeys, a one-class check (every column kalipta); the report says so. No LOG.md line is written here.
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import json
import math
import numbers
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dr_isaac as I  # noqa: E402  (also puts scripts/cmp728 and scripts/isaac on sys.path)
import dr_world as W  # noqa: E402
import plan as P  # noqa: E402

import croprule  # noqa: E402  (scripts/cmp728, frozen, imported read-only)
import datagen_post  # noqa: E402  (scripts/cmp728/sim3d, frozen, imported read-only; dr_isaac imports it too)
import frame_ref  # noqa: E402  (scripts/isaac, imported read-only)
import m5_paths  # noqa: E402
import paths  # noqa: E402
import scene_pkg  # noqa: E402
import traj_read  # noqa: E402
import trajectory  # noqa: E402

DATASET = I.DATASET
CAM_H_M = 1.45                      # camera height above the storey floor for the renders (spec design 5)
VIEW_DT_S = 10.0                    # time between the samples of a view tour (module docstring)
CAMERA_HZ = 1.0 / VIEW_DT_S
VEHICLE = "robot"                   # the plan's tour vehicle whose samples keep h (Task 0 finding)
VIEW_KIND = "views"                 # the meta's kind of a view tour
POSE_KEYS = traj_read.POSE_KEYS
CODE_FILES = ("dr_isaac_render.py", "dr_isaac.py", "dr_world.py", "plan.py")
ISAAC_CODE_FILES = ("frame_ref.py", "m4_paths.py", "paths.py", "traj_read.py", "trajectory.py")
VIEW_RULE = "view position, z = floor_top + 1.45 m (h 1.45), yaw at dr_world.column_centre, pitch 0, roll 0"
_NEAR_M = 1e-9
# Task 5
REPO = os.path.dirname(os.path.dirname(HERE))
OUT_DIR = os.path.join(REPO, "work", "out", "samedata", "drone", "isaac")    # crops and labels (read at call time)
CROP_SET = "varied"                 # the colour set that is cropped and labelled (spec design 5)
JPEG_Q = 95                         # arm5's crops3 rule (the window adapters' training crops)
MIN_SHARE = 0.5                     # a view counts for labelling at this visible share (datagen_post.MIN_SHARE)
OCC_MARGIN_M = 0.01                 # an occluder lies this much nearer than the prism (datagen_math.js OCC_MARGIN)
MAX_WINDOW_FRAMES = datagen_post.MAX_WINDOW_FRAMES    # 64: a larger window is not cut (datagen_post.window_too_large)
CLASSES = ("dokulmus", "kalipta", "filiz")
CLASS_OF_STATE = {"concrete": "dokulmus", "formwork": "kalipta", "starter_bars": "filiz"}    # arm5.STATES
LABEL_SEEDS = (0, 1, 2)             # the three window adapters (dr_twin.SEEDS)
CROPS_FORMAT = "drone-isaac-crops/1"
LABELS_FORMAT = "drone-isaac-labels/1"
CROPS_RECORD = "views.json"         # written last in a crops folder
FRAME_FILES = ("rgb.jpg", "inst.png", "depth.png")
LABEL_CODE_FILES = ("dr_isaac_render.py", "dr_isaac.py", "dr_world.py", "dr_twin.py", "r2_qwen3vl.py")
CROP_RULE = {"window": "croprule.window_of of croprule.silhouette_points of the column's BIM corners from (x, y, h), "
                       "croprule.cam_matrix of the pose, croprule.Camera()",
             "crop": "the window clipped to the frame, cut from the varied set's rgb.jpg, JPEG q95 (arm5 crops3)",
             "visible_share": "datagen_math.js visibleShare: prism pixels of window and frame not hidden by another "
                              "instance (not 0, not a slab) nearer than the prism by more than the margin",
             "prism": "the column's BIM obb from the floor to the storey's soffit, depth along the optical axis at "
                      "pixel centres",
             "window_too_large": "datagen_post.window_too_large: a window over max_window_frames frames in area is "
                                 "not counted and not cut, as datagen_post.crops_for_frame skips it",
             "min_share": MIN_SHARE, "margin_m": OCC_MARGIN_M, "max_window_frames": MAX_WINDOW_FRAMES, "jpeg_q": JPEG_Q}


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _finite(v) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)


def _integer(v) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def code_hashes() -> dict:
    """{file name: first 16 hex digits of its sha256} of CODE_FILES (scripts/samedata) and ISAAC_CODE_FILES."""
    out = {}
    for name in CODE_FILES:
        with open(os.path.join(HERE, name), "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()[:16]
    out.update(paths.code_hashes(*ISAAC_CODE_FILES))
    return out


# ------------------------------------------------------------------------------------------------ view poses
def view_poses(episode: dict, s) -> list[dict]:
    """The camera pose of every view of episode on the storey-draw s (an IsaacStorey), in view order (module
    docstring). episode is run_episode's dict or a Task 3 episode file (dr_isaac._nav_episode: the identity at the
    top level, run_episode's dict under "result"). ValueError for an episode of another storey-draw, a Task 3 file of
    another format or without its fingerprint, views not in run_episode's form, a column the storey lacks and a view
    position at the column centre."""
    if not isinstance(episode, dict):
        raise ValueError(f"an episode is a dict (run_episode's form), not {type(episode).__name__}")
    levels = [("episode's", episode)]
    if "result" in episode:                                      # a Task 3 episode file
        if episode.get("format") != I.EPISODE_FORMAT:
            raise ValueError(f"the episode file's format {episode.get('format')!r} is not {I.EPISODE_FORMAT!r}")
        if not isinstance(episode["result"], dict) or not isinstance(episode["result"].get("fingerprint"), str):
            raise ValueError("the episode file's result must be run_episode's dict, with its fingerprint")
        levels.append(("episode's result", episode["result"]))
    for where, doc in levels:
        for name, want in (("key", s.key), ("draw", s.draw), ("storey", int(s.storey_index))):
            got = doc.get(name)
            if isinstance(got, bool) or got != want:
                raise ValueError(f"the {where} {name} {got!r} is not the storey-draw's {want!r}")
        fp = doc.get("fingerprint")
        if fp is not None and fp != W.storey_fingerprint(s.storey):
            raise ValueError(f"the {where} fingerprint {fp!r} is not that of the storey-draw {s.key}; it was flown "
                             f"on another export")
    views = levels[-1][1].get("views")
    if not isinstance(views, list):
        raise ValueError("the episode's views must be a list of {column, x, y, step} (run_episode's form)")
    index = {str(c): k for k, c in enumerate(s.storey.column_ids)}
    z = float(s.floor_top) + CAM_H_M
    out = []
    for k, v in enumerate(views):
        try:
            col, x, y, step = str(v["column"]), float(v["x"]), float(v["y"]), v["step"]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"view {k} of {s.key} is not {{column, x, y, step}} ({e!r})") from e
        if col not in index:
            raise ValueError(f"view {k}: column {col} is not a column of {s.key}")
        if not _integer(step):
            raise ValueError(f"view {k}: step {step!r} is not an integer")
        cx, cy = (float(c) for c in W.column_centre(s.storey.columns[index[col]]))
        dx, dy = cx - x, cy - y
        if not (math.isfinite(x) and math.isfinite(y)) or math.hypot(dx, dy) < _NEAR_M:
            raise ValueError(f"view {k}: the position ({x!r}, {y!r}) gives no direction to column {col}'s centre")
        out.append({"x": x, "y": y, "z": z, "h": CAM_H_M, "yaw_deg": _wrap_deg(math.degrees(math.atan2(dy, dx))),
                    "pitch_deg": 0.0, "roll_deg": 0.0, "column": col, "step": int(step)})
    return out


# ------------------------------------------------------------------------------------------------ view tours
def _check_names(stem: str, indices) -> None:
    """m5_paths.check_name of a tour stem and of the plan frame keys "<stem>-<index:04d>" that its samples give
    (plan.build_plan's keys, which name the M5 raw, encoded and crop folders): ValueError naming the part and the mark
    (paths._REFUSED, m5_paths.SAMEDATA_MARKS or the folder name 'labels'). Indices that are not integers are left to
    plan.build_plan, which refuses them before a plan is written."""
    m5_paths.check_name(stem)
    for i in indices:
        if _integer(i):
            m5_paths.check_name(f"{stem}-{int(i):04d}")


def view_tour_content(stem: str, poses, draw: str, storey: int, dataset: str = DATASET, source=None) -> dict:
    """The view tour of poses (view_poses' dicts: POSE_KEYS finite, h included, and a column id) on the storey of the
    draw of dataset, as trajectory.write takes it: {"meta", "arrays"} (module docstring). ValueError for a stem that
    is not plain or that, or one of its frame keys, holds a refusal mark (_check_names), a draw the dataset lacks, no
    pose, a pose without its finite values or column, and a pose whose z - h is not within 1 mm of the storey's floor
    top (plan.camera_storey). Nothing is written."""
    if not paths.is_plain(stem):
        raise ValueError(f"{stem!r} is not a plain tour stem")
    m5_paths.check_name(stem)
    if not _integer(storey):
        raise ValueError(f"storey must be a storey index, not {storey!r}")
    storey = int(storey)
    recs = I.draw_records(dataset)
    if draw not in recs:
        raise ValueError(f"{dataset} has no draw {draw!r}")
    poses = list(poses)
    if not poses:
        raise ValueError("a view tour needs at least one pose")
    _check_names(stem, range(len(poses)))
    tops = P.floor_tops()
    rows, times, goals = [], [], []
    for i, p in enumerate(poses):
        if not isinstance(p, dict) or not all(k in p and _finite(p[k]) for k in POSE_KEYS):
            raise ValueError(f"pose {i}: a view pose holds the finite numbers {POSE_KEYS} (h included)")
        col, step = p.get("column"), p.get("step")
        if not isinstance(col, str) or not col:
            raise ValueError(f"pose {i}: no column id")
        if step is not None and not _integer(step):
            raise ValueError(f"pose {i}: step {step!r} is not an integer")
        pose = {k: float(p[k]) for k in POSE_KEYS}
        try:
            got = P.camera_storey(pose, tops)
        except ValueError as e:
            raise ValueError(f"pose {i}: {e}; the tour runs on storey {storey}") from e
        if got != storey:
            raise ValueError(f"pose {i}: z - h is the floor top of storey {got}, not of the tour's storey {storey}")
        t = i * VIEW_DT_S
        rows.append([pose[k] for k in POSE_KEYS])
        times.append(t)
        goals.append({"id": col, "status": "captured", "goal_pose": dict(pose), "reached_pose": dict(pose),
                      "arrival_t": t, "step": None if step is None else int(step)})
    meta = {"format": traj_read.FORMAT, "vehicle": VEHICLE, "kind": VIEW_KIND, "tour": stem, "seed": None,
            "dataset": dataset, "draw": draw, "storey": storey, "scene_draw": copy.deepcopy(recs[draw]),
            "sampling": {"camera_hz": CAMERA_HZ, "lidar_window_s": None}, "sample_hz": None,
            "duration_s": times[-1], "frames": dict(traj_read.FRAMES), "mounts": {"camera": [0.0, 0.0, CAM_H_M]},
            "lidars": {}, "floor_tops": tops, "goals": goals, "flights": None,
            "views": {"rule": VIEW_RULE, "dt_s": VIEW_DT_S, "camera_h_m": CAM_H_M, "source": source},
            "code": code_hashes(), "versions": {"python": platform.python_version(), "numpy": np.__version__}}
    arrays = {"cam_sample_t": np.array(times, np.float64),
              "cam_sample_pose": np.array(rows, np.float64).reshape(-1, len(POSE_KEYS))}
    return {"meta": meta, "arrays": arrays}


def write_view_tour(stem: str, poses, draw: str, storey: int, dataset: str = DATASET, source=None) -> str:
    """Write the view tour of poses (view_tour_content) as <stem>.npz and then <stem>.json in
    m4_paths.m4_folder("trajectories") through trajectory.write (mode "xb"; FileExistsError, before anything is
    written, when either exists) and return the stem, the name by which traj_read and the plans read it. A stem or
    frame key with a refusal mark is refused (ValueError) by view_tour_content before anything is written."""
    content = view_tour_content(stem, poses, draw, storey, dataset, source)
    trajectory.write(stem, content)
    return stem


# ------------------------------------------------------------------------------------------------ render plan
def build_render_plan(name: str, tours, dataset: str = DATASET) -> str:
    """The samedata plan name of the camera samples of tours (stems, or (stem, [index, ...]) pairs), built with
    plan.build_plan and written with plan.write_plan; returns the plan's path (module docstring). ValueError for a
    plan name that is not plain or holds a refusal mark (m5_paths.check_name) and FileExistsError for an existing plan
    name, before any work; ValueError for a tour stem with a refusal mark (before the tour is read) or a frame key with
    one (_check_names), no tour, a tour that is not a view tour and, naming the draw, a draw without M5 stages, before
    the plan is written."""
    if not paths.is_plain(name):
        raise ValueError(f"{name!r} is not a plain plan name")
    m5_paths.check_name(name)
    target = P.plan_path(name)
    for p in (target, target + ".sha256"):
        if os.path.lexists(p):
            raise FileExistsError(f"{p} exists; a plan is written once (use a new name)")
    frame_ref.confirm_base_dataset(os.path.join(paths.DATASETS_DIR, dataset))
    spec, draws = [], []
    for item in tours:
        stem, indices = (item, None) if isinstance(item, str) else tuple(item)
        if not isinstance(stem, str) or not paths.is_plain(stem):
            raise ValueError(f"{stem!r} is not a plain tour stem")
        m5_paths.check_name(stem)                                # before the tour is read
        content = traj_read.read(stem)
        meta = content["meta"]
        if meta.get("vehicle") != VEHICLE or meta.get("kind") != VIEW_KIND:
            raise ValueError(f"tour {stem} is not a view tour (vehicle {meta.get('vehicle')!r}, kind "
                             f"{meta.get('kind')!r}; a view tour has {VEHICLE!r} and {VIEW_KIND!r})")
        draw = meta.get("draw")
        if not isinstance(draw, str) or P.DRAW_KEY.fullmatch(draw) is None:
            raise ValueError(f"tour {stem}: draw {draw!r} is not a draw key")
        n = len(traj_read.camera_samples(content))
        spec.append((stem, list(range(n)) if indices is None else list(indices)))
        _check_names(stem, spec[-1][1])
        draws.append(draw)
    if not spec:
        raise ValueError("a render plan needs at least one view tour")
    for draw in sorted(set(draws)):
        I.require_stages(draw, dataset=dataset)
    return P.write_plan(P.build_plan(name, dataset, [], spec))


# ------------------------------------------------------------------------------------------------ Task 5: geometry
@functools.lru_cache(maxsize=1)
def _scene():
    return scene_pkg.load_scene(I.PACKAGE)


def slab_ids() -> tuple:
    """The element ids of the scene's slabs (role "slab"), which never occlude in the visible-share rule (the
    browser's run.slabIds)."""
    return tuple(sorted(int(e.id) for e in _scene().elements if e.role == "slab"))


def column_prism(s, column) -> dict:
    """The BIM prism of column (its id in s.storey.column_ids) on the storey-draw s: {column, element_id, corners
    ((4, 2) BIM obb corners, goals' order), center (their mean), z0 0.0, z1 (the storey's soffit - floor top), heights
    above the floor}. ValueError for a column the storey lacks or a floor top other than the scene package's."""
    ids = [str(c) for c in s.storey.column_ids]
    if str(column) not in ids:
        raise ValueError(f"column {column} is not a column of {s.key}")
    k = ids.index(str(column))
    corners = np.asarray(s.storey.meta["bim_columns"][k], float)[:, :2]
    st = _scene().meta["storeys"][int(s.storey_index)]
    top, soffit = float(st["floor_top"]), float(st["soffit"])
    if abs(top - float(s.floor_top)) > 1e-6 or not soffit > top:
        raise ValueError(f"{s.key}: the scene package gives floor top {top} and soffit {soffit}, the storey-draw "
                         f"floor top {s.floor_top}")
    return {"column": str(column), "element_id": int(s.storey.meta["element_ids"][k]), "corners": corners,
            "center": corners.mean(axis=0), "z0": 0.0, "z1": soffit - top}


def _camera(cam):
    cam = croprule.Camera() if cam is None else cam
    if any(float(v) != 0.0 for v in (cam.k1, cam.k2, cam.p1, cam.p2)):
        raise ValueError("the crop rule here takes pinhole cameras only (the M5 camera has no distortion)")
    return cam


def _rotation(pose) -> np.ndarray:
    return croprule.cam_matrix(math.radians(float(pose["yaw_deg"])), math.radians(float(pose["pitch_deg"])),
                               math.radians(float(pose["roll_deg"])))


def _cam_xyz(pose) -> np.ndarray:
    """The camera in croprule's frame: plan x, y and the height h above the floor."""
    if not all(_finite(pose.get(k)) for k in ("x", "y", "h")):
        raise ValueError(f"a view pose needs finite x, y and h (height above the floor), not {pose!r}")
    return np.array([float(pose["x"]), float(pose["y"]), float(pose["h"])])


def view_window(prism, pose, cam=None) -> dict | None:
    """{L, R (silhouette edges), window (croprule.window_of, may leave the frame), crop_window (the window clipped to
    the frame, None when they do not meet)} of the prism seen from pose; None when a silhouette sample lies behind the
    camera (croprule.silhouette_points)."""
    cam = _camera(cam)
    sp = croprule.silhouette_points(np.asarray(prism["corners"], float), np.asarray(prism["center"], float),
                                    _cam_xyz(pose), _rotation(pose), cam)
    if sp is None:
        return None
    left, right = sp
    win = [int(v) for v in croprule.window_of(left, right, cam.width, cam.height)]
    crop = [max(0, win[0]), max(0, win[1]), min(cam.width, win[2]), min(cam.height, win[3])]
    return {"L": left, "R": right, "window": win,
            "crop_window": crop if crop[2] > crop[0] and crop[3] > crop[1] else None}


def prism_depth(prism, pose, rect=None, cam=None) -> np.ndarray:
    """(H, W) float64: the camera depth (along the optical axis) of the prism drawn alone (its convex footprint from
    z0 to z1 above the floor) at each pixel centre (i + 0.5, j + 0.5) of rect ([x0, y0, x1, y1), default the frame),
    0 where the pixel's ray misses it or outside rect. A ray from a camera inside the prism counts as a miss."""
    cam = _camera(cam)
    out = np.zeros((cam.height, cam.width))
    x0, y0, x1, y1 = (0, 0, cam.width, cam.height) if rect is None else (int(v) for v in rect)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(cam.width, x1), min(cam.height, y1)
    if x1 <= x0 or y1 <= y0:
        return out
    rot, c = _rotation(pose), _cam_xyz(pose)
    xn = ((np.arange(x0, x1) + 0.5 - cam.cx) / cam.fx)[None, :]
    yn = ((np.arange(y0, y1) + 0.5 - cam.cy) / cam.fy)[:, None]
    poly = np.asarray(prism["corners"], float)
    area2 = float(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1)))
    if area2 < 0:
        poly = poly[::-1]
    planes = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        n = np.array([q[1] - p[1], p[0] - q[0], 0.0])            # outward normal of a counter-clockwise edge
        planes.append((n, float(n[:2] @ p)))
    planes += [(np.array([0.0, 0.0, 1.0]), float(prism["z1"])), (np.array([0.0, 0.0, -1.0]), -float(prism["z0"]))]
    shape = (y1 - y0, x1 - x0)
    t_near, t_far = np.full(shape, -np.inf), np.full(shape, np.inf)
    miss = np.zeros(shape, bool)
    for n, d in planes:
        a, b, e = float(rot[0] @ n), float(rot[1] @ n), float(rot[2] @ n)   # ray direction = xn R0 + yn R1 + R2
        denom = a * xn + b * yn + e
        num = d - float(n @ c)                                   # inside the plane's half-space: n . X <= d
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / denom
        enter, leave = denom < 0, denom > 0
        t_near = np.where(enter, np.maximum(t_near, t), t_near)
        t_far = np.where(leave, np.minimum(t_far, t), t_far)
        miss |= (denom == 0) & (num < 0)
    hit = ~miss & (t_near <= t_far) & (t_near > 0)
    out[y0:y1, x0:x1] = np.where(hit, t_near, 0.0)
    return out


def visible_share(inst, depth_m, prism_m, element_id, window, ignore=(), margin: float = OCC_MARGIN_M) -> dict:
    """{solo, visible, share} of the training crop rule (datagen_math.js visibleShare) on full-frame arrays: over the
    pixels of window ([x0, y0, x1, y1), clipped to the frame) where prism_m > 0, a pixel is hidden when inst (id + 1,
    0 none) is neither element_id + 1 nor 0 nor an id of ignore + 1 and depth_m < prism_m - margin; visible = solo -
    hidden; share = visible / solo, 0.0 when solo is 0."""
    inst = np.asarray(inst)
    h, w = inst.shape[:2]
    u0, u1 = max(0, int(window[0])), min(w, int(window[2]))
    v0, v1 = max(0, int(window[1])), min(h, int(window[3]))
    if u1 <= u0 or v1 <= v0:
        return {"solo": 0, "visible": 0, "share": 0.0}
    q = inst[v0:v1, u0:u1].astype(np.int64)
    d = np.asarray(depth_m, float)[v0:v1, u0:u1]
    p = np.asarray(prism_m, float)[v0:v1, u0:u1]
    on = p > 0
    skip = np.isin(q - 1, np.asarray([int(i) for i in ignore], np.int64))
    hidden = on & (q != int(element_id) + 1) & (q != 0) & ~skip & (d < p - float(margin))
    solo, hid = int(on.sum()), int(hidden.sum())
    return {"solo": solo, "visible": solo - hid, "share": (solo - hid) / solo if solo else 0.0}


# ------------------------------------------------------------------------------------------------ Task 5: crops
def _plain(x):
    """x with numpy values made plain Python (JSON); a non-finite float becomes None."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (numbers.Integral, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    return x


def _json_bytes(obj) -> bytes:
    return (json.dumps(_plain(obj), indent=1, allow_nan=False) + "\n").encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_once(path: str, data: bytes) -> None:
    """Create path with data ("xb"); an existing file is kept when it holds exactly data, else ValueError."""
    try:
        with open(path, "xb") as f:
            f.write(data)
    except FileExistsError:
        with open(path, "rb") as f:
            if f.read() != data:
                raise ValueError(f"{paths.posix(path)} exists with other bytes; outputs are never overwritten "
                                 f"(move it away with mv -n)") from None


def _label_code() -> dict:
    out = {}
    for name in LABEL_CODE_FILES:
        with open(os.path.join(HERE, name), "rb") as f:
            out[name] = _sha(f.read())[:16]
    with open(croprule.__file__, "rb") as f:
        out["croprule.py"] = _sha(f.read())[:16]
    return out


def crops_folder(plan_name: str) -> str:
    """OUT_DIR/crops_<plan> (OUT_DIR read at call time)."""
    if not paths.is_plain(plan_name):
        raise ValueError(f"{plan_name!r} is not a plain plan name")
    return os.path.join(OUT_DIR, f"crops_{plan_name}")


def labels_path(plan_name: str) -> str:
    """OUT_DIR/labels_<plan>.json (OUT_DIR read at call time)."""
    if not paths.is_plain(plan_name):
        raise ValueError(f"{plan_name!r} is not a plain plan name")
    return os.path.join(OUT_DIR, f"labels_{plan_name}.json")


def _plan_views(plan_name: str) -> tuple:
    """(plan sha256, {stem: tour meta}, [{key, tour, index, draw, storey, column, pose}] in plan order). ValueError for
    a frame that is not a view tour sample or that disagrees with its tour."""
    plan = P.read_plan(plan_name)
    sha = P.sha256(P.plan_bytes(plan))
    tours, views = {}, []
    for f in plan["frames"]:
        m = P.TOUR_KEY.fullmatch(f["key"]) if f["source"] == "tour" else None
        if m is None:
            raise ValueError(f"frame {f['key']}: crop_views takes view tour samples only, not a {f['source']} frame")
        stem, index = m.group(1), int(m.group(2))
        if stem not in tours:
            meta = traj_read.read(stem)["meta"]
            if meta.get("vehicle") != VEHICLE or meta.get("kind") != VIEW_KIND:
                raise ValueError(f"frame {f['key']}: tour {stem} is not a view tour")
            tours[stem] = meta
        meta = tours[stem]
        draw, goals = plan["draws"][f["draw"]]["key"], meta.get("goals") or []
        if draw != meta.get("draw") or f["camera_storey"] != meta.get("storey") or not 0 <= index < len(goals):
            raise ValueError(f"frame {f['key']}: draw {draw}, camera storey {f['camera_storey']} or sample {index} do "
                             f"not agree with tour {stem} (draw {meta.get('draw')}, storey {meta.get('storey')}, "
                             f"{len(goals)} goals)")
        views.append({"key": f["key"], "tour": stem, "index": index, "draw": draw, "storey": int(meta["storey"]),
                      "column": str(goals[index]["id"]), "pose": dict(f["pose"])})
    return sha, tours, views


def _frame_folder(plan_name: str, sha: str, view: dict) -> tuple:
    """(folder, meta) of a view's finished encoded frame of CROP_SET, checked (module docstring); ValueError naming
    the key otherwise."""
    key = view["key"]
    folder = m5_paths.m5_folder("encoded", plan_name, CROP_SET, key)
    meta_path = paths.check_allowed(os.path.join(folder, "meta.json"))
    if not os.path.isfile(meta_path):
        raise ValueError(f"frame {key}: no finished {CROP_SET} frame in {paths.posix(folder)} (meta.json, which "
                         f"post_m5 writes last, is missing); nothing is cropped before every frame is there")
    meta = json.loads(paths.read_bytes(meta_path))
    for name, want in (("plan", plan_name), ("plan_sha256", sha), ("key", key), ("set", CROP_SET)):
        if meta.get(name) != want:
            raise ValueError(f"frame {key}: its meta.json names {name} {meta.get(name)!r}, not {want!r}")
    pose = meta.get("pose") if isinstance(meta.get("pose"), dict) else {}
    if any(pose.get(k) != view["pose"][k] for k in POSE_KEYS):
        raise ValueError(f"frame {key}: its meta.json pose {pose} is not the plan frame's {view['pose']}")
    files = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    for name in FRAME_FILES:
        if not os.path.isfile(paths.check_allowed(os.path.join(folder, name))):
            hint = " (hlg_cut.py cuts it from planes.npz)" if name == "rgb.jpg" else ""
            raise ValueError(f"frame {key}: no {name} in {paths.posix(folder)}{hint}")
        if name != "rgb.jpg" and not isinstance(files.get(name), str):
            raise ValueError(f"frame {key}: its meta.json records no sha256 of {name}")
    return folder, meta


def _read_labels(folder: str, meta: dict, cam) -> tuple:
    """(inst uint16, depth in metres) of an encoded frame, each checked against meta.json's sha256 and the frame."""
    import encode
    out = []
    for name in ("inst.png", "depth.png"):
        data = paths.read_bytes(os.path.join(folder, name))
        if _sha(data) != meta["files"][name]:
            raise ValueError(f"{paths.posix(folder)}/{name}: sha256 {_sha(data)} is not meta.json's")
        a = encode.decode_png(data, name)
        if a.dtype != np.uint16 or a.shape != (cam.height, cam.width):
            raise ValueError(f"{paths.posix(folder)}/{name}: {a.dtype} {a.shape}, not uint16 ({cam.height}, "
                             f"{cam.width})")
        out.append(a)
    return out[0], out[1].astype(np.float64) / 1000.0


def _read_rgb(folder: str, cam) -> np.ndarray:
    import cv2
    data = paths.read_bytes(os.path.join(folder, "rgb.jpg"))
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None or img.shape != (cam.height, cam.width, 3):
        raise ValueError(f"{paths.posix(folder)}/rgb.jpg does not decode to ({cam.height}, {cam.width}, 3)")
    return img


def _jpeg(img) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def _read_crops(record: str, plan_name: str, sha: str) -> dict:
    """The finished crops record of plan_name, checked: its plan and sha256 and every counted crop's sha256."""
    with open(record, "rb") as f:
        doc = json.loads(f.read())
    if doc.get("format") != CROPS_FORMAT or doc.get("plan") != plan_name or doc.get("plan_sha256") != sha:
        raise ValueError(f"{paths.posix(record)}: format {doc.get('format')!r}, plan {doc.get('plan')!r} or sha256 "
                         f"{doc.get('plan_sha256')!r} is not this plan's ({plan_name}, {sha}): cut for another plan")
    for row in doc["views"]:
        if row["counted"]:
            with open(row["path"], "rb") as f:
                if _sha(f.read()) != row["sha256"]:
                    raise ValueError(f"{row['path']}: sha256 is not the crops record's")
    return doc


def _crops(plan_name: str) -> dict:
    """The crops record of plan_name (crop_views), cut now or read back when finished."""
    out = crops_folder(plan_name)
    record = os.path.join(out, CROPS_RECORD)
    sha, tours, views = _plan_views(plan_name)
    if os.path.isfile(record):
        return _read_crops(record, plan_name, sha)
    checked = [_frame_folder(plan_name, sha, v) for v in views]         # every input first: never a partial set
    cam, ignore, storeys, rows = croprule.Camera(), slab_ids(), {}, []
    t0 = time.time()
    for v, (folder, meta) in zip(views, checked):
        sk = (v["draw"], v["storey"])
        if sk not in storeys:
            storeys[sk] = I.load_storey(*sk)
        prism = column_prism(storeys[sk], v["column"])
        row = {"code": v["key"], "key": v["key"], "tour": v["tour"], "index": v["index"], "draw": v["draw"],
               "storey": v["storey"], "column": v["column"], "element_id": prism["element_id"], "window": None,
               "crop_window": None, "visible_share": 0.0, "solo_pixels": 0, "visible_pixels": 0, "counted": False,
               "reason": "behind_camera", "path": None, "sha256": None}
        g = view_window(prism, v["pose"], cam)
        too_large = g is not None and datagen_post.window_too_large(g["window"], cam.width, cam.height)
        if g is not None:
            row.update(window=g["window"], crop_window=g["crop_window"],
                       reason="window_too_large" if too_large else "out_of_frame")
        if g is not None and g["crop_window"] is not None:
            inst, depth_m = _read_labels(folder, meta, cam)
            vs = visible_share(inst, depth_m, prism_depth(prism, v["pose"], g["crop_window"], cam),
                               prism["element_id"], g["window"], ignore)
            counted = vs["share"] >= MIN_SHARE and not too_large
            row.update(visible_share=vs["share"], solo_pixels=vs["solo"], visible_pixels=vs["visible"],
                       counted=counted, reason="counted" if counted else "window_too_large" if too_large else
                       "occluded" if vs["solo"] else "no_prism_pixels")
            if counted:
                x0, y0, x1, y1 = g["crop_window"]
                data = _jpeg(_read_rgb(folder, cam)[y0:y1, x0:x1])
                os.makedirs(out, exist_ok=True)
                path = os.path.join(out, v["key"] + ".jpg")
                _write_once(path, data)
                row.update(path=paths.posix(path), sha256=_sha(data))
        rows.append(row)
    doc = {"format": CROPS_FORMAT, "plan": plan_name, "plan_sha256": sha, "set": CROP_SET, "rule": CROP_RULE,
           "slab_ids": list(ignore), "camera": {k: getattr(cam, k) for k in ("width", "height", "fx", "fy", "cx",
                                                                               "cy")},
           "tours": {stem: {"draw": m.get("draw"), "storey": m.get("storey"),
                            "source": (m.get("views") or {}).get("source")} for stem, m in tours.items()},
           "views_listed": len(rows), "views_counted": int(sum(r["counted"] for r in rows)), "views": rows,
           "code": _label_code(), "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1)}
    data = _json_bytes(doc)
    os.makedirs(out, exist_ok=True)
    with open(record, "xb") as f:
        f.write(data)
    return json.loads(data)


def crop_views(plan_name: str) -> list[dict]:
    """The views of the plan plan_name (view tour samples rendered in the varied set): each view's window, visible
    share and, for a counted view, its JPEG q95 crop, written once into crops_folder(plan) with views.json last
    (module docstring). A finished crops folder is read back, not cut again. ValueError naming the key, before
    anything is written, for a frame without its finished encoded files."""
    return _crops(plan_name)["views"]


# ------------------------------------------------------------------------------------------------ Task 5: labels
def _adapter_predictor() -> tuple:
    """(predict(seed, rows) -> {code: [p per CLASSES]}, the adapters record filled as it runs, the model record):
    r2_qwen3vl's window adapters, as dr_twin.cmd_label runs them (GPU)."""
    import arm5 as F
    import r2_qwen3vl as RQ
    import torch
    if tuple(F.CLASSES) != CLASSES or dict(F.STATES) != CLASS_OF_STATE:
        raise ValueError(f"class order differs: model {F.CLASSES} {F.STATES}, here {CLASSES} {CLASS_OF_STATE}")
    _C, L = RQ.patch()
    proc = L.load_processor()
    ids = RQ.answer_ids(proc.tokenizer)
    adapters = {}

    def predict(seed: int, rows: list) -> dict:
        adapter = os.path.join(RQ.arm_root(), "models", RQ.model_name(seed, ""))
        model, check = L.load_checked(adapter)
        adapters[int(seed)] = {"adapter": paths.posix(adapter), "check": check}
        try:
            return RQ._predict(model, proc, rows, ids)
        finally:
            del model
            torch.cuda.empty_cache()

    return predict, adapters, {"model": RQ.QWEN3_ID, "revision": RQ.QWEN3_REV}


def _pooled(summaries: list) -> dict:
    keys = ("columns", "columns_with_truth", "viewed", "viewed_with_truth", "fused_correct", "single_correct",
            "views_with_truth", "view_correct", "views_missing")
    s = {k: int(sum(x[k] for x in summaries)) for k in keys}
    n, nv, nw = s["columns_with_truth"], s["viewed_with_truth"], s["views_with_truth"]
    s.update(fused_accuracy_of_truth=s["fused_correct"] / n if n else 0.0,
             single_accuracy_of_truth=s["single_correct"] / n if n else 0.0,
             fused_accuracy_of_viewed=s["fused_correct"] / nv if nv else 0.0,
             single_accuracy_of_viewed=s["single_correct"] / nv if nv else 0.0,
             view_accuracy=s["view_correct"] / nw if nw else 0.0)
    return s


def label(plan_name: str, device: str = "cuda", predict=None) -> dict:
    """Label the counted views of the plan plan_name with the three window adapters and fuse them per tour against the
    storey truth (module docstring); write labels_path(plan) once and return its content. FileExistsError for an
    existing labels file and ValueError for a device other than CUDA without a stand-in predict, before any work."""
    out = labels_path(plan_name)
    if os.path.lexists(out):
        raise FileExistsError(f"{out} exists; labels are written once (move it away with mv -n)")
    if predict is None and not str(device).startswith("cuda"):
        raise ValueError(f"the window adapters run on the GPU (device cuda), not on {device!r}")
    import dr_twin as T
    if tuple(T.CLASSES) != CLASSES or tuple(T.SEEDS) != LABEL_SEEDS:
        raise ValueError(f"dr_twin's classes {T.CLASSES} or seeds {T.SEEDS} are not {CLASSES} and {LABEL_SEEDS}")
    gpu = T.gpu_guard(device)
    crops = _crops(plan_name)
    rows = crops["views"]
    items = [{"code": r["code"], "path": r["path"]} for r in rows if r["counted"]]
    if predict is None:
        predict, adapters, model = _adapter_predictor()
        predictor = "r2_qwen3vl window adapters (Qwen3-VL-4B, seeds 0-2)"
    else:
        adapters, model = {}, None
        predictor = f"stand-in {getattr(predict, '__name__', type(predict).__name__)}"
    t0 = time.time()
    probs = {}
    for seed in LABEL_SEEDS:
        got = predict(seed, [dict(it) for it in items]) if items else {}
        probs[seed] = {str(code): [float(p) for p in got[code]] for code in got}
    tours, storeys = {}, {}
    for stem, rec in crops["tours"].items():
        mine = [r for r in rows if r["tour"] == stem]
        sk = (rec["draw"], int(rec["storey"]))
        if sk not in storeys:
            storeys[sk] = I.load_storey(*sk)
        s = storeys[sk]
        truth = {c: CLASS_OF_STATE[s.truth[c]] for c in s.storey.column_ids if s.truth.get(c) in CLASS_OF_STATE}
        views = [{"code": r["code"], "column": r["column"]} for r in mine if r["counted"]]
        fused = T.fuse_labels(views, probs, truth, columns=list(s.storey.column_ids))
        tours[stem] = {"draw": s.draw, "storey": s.storey_index, "key": s.key, "source": rec.get("source"),
                       "views_listed": len(mine), "views_counted": len(views), **fused}
    summary = {"tours": len(tours), "views_listed": len(rows), "views_counted": len(items),
               **_pooled([t["summary"] for t in tours.values()])}
    doc = {"format": LABELS_FORMAT, "plan": plan_name, "plan_sha256": crops["plan_sha256"], "set": CROP_SET,
           "crops": {"record": paths.posix(os.path.join(crops_folder(plan_name), CROPS_RECORD)),
                     "rule": crops["rule"]},
           "predictor": predictor, "model": model, "adapters": adapters, "seeds": list(LABEL_SEEDS),
           "classes": list(CLASSES), "class_of_state": CLASS_OF_STATE, "device": device, "gpu_check": gpu,
           "truth_source": "dr_isaac.load_storey truth (goals.targets states of the draw) mapped by class_of_state",
           "note": "in-domain: the window adapters were fine-tuned on Isaac Sim renders of this building; on "
                   "formwork_deck storeys every column is formwork (kalipta), a one-class check",
           "summary": summary, "tours": tours, "probs_by_seed": probs, "code": _label_code(),
           "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1)}
    data = _json_bytes(doc)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out, "xb") as f:
        f.write(data)
    return json.loads(data)


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Crops and labels of the drone's Isaac views (plan Task 5)")
    ap.add_argument("cmd", choices=("crops", "label"))
    ap.add_argument("--plan", required=True, help="the render plan's name (its varied set rendered and cut)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.cmd == "crops":
        rows = crop_views(a.plan)
        print(json.dumps({"plan": a.plan, "views": len(rows), "counted": int(sum(r["counted"] for r in rows)),
                          "out": paths.posix(crops_folder(a.plan))}))
    else:
        doc = label(a.plan, a.device)
        print(json.dumps({"plan": a.plan, "summary": doc["summary"], "out": paths.posix(labels_path(a.plan))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
