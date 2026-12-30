"""CMP 728: the robot's inspection tours on the real floors and the choice of real test views (protocol D3, D4, D5;
CONTRACTS v2 'Real crops').

For each floor (Kat_1 = '1d', Kat_2 = '2d') and tour seed k in {0, 1, 2}:
1. Grid: robot.OccupancyGrid(site_geom.obstacles(floor), site_geom.slab_outline(floor), res=0.10).
2. Candidate views of each of the 51 targets (croprule.load_elements keys): the rows of
   work/out/main_finding/views/views.json ('views') of that floor and key with 2.0 <= dist_m <= 6.0.
   BIM-only ranking score (lower is better):
       |dist_m - 3.5| + |wrap(bearing to the element centre - heading)| / 44.5 deg + 2 * (1 - vis_frac),
   ties broken by item name. Only dist_m, vis_frac (BIM visibility), the stored R0 pose and the element centre enter;
   no pixel or label field of views.json is read by the ranking or the acceptance.
3. Goal of a column: the best candidate's pose (x_m, y_m, heading_deg) plus jitter drawn from
   numpy.random.default_rng([20261128, floor index, k, column index]): an offset uniform in a disk of radius 0.3 m and
   a heading offset uniform in +-10 deg. If that goal is not plannable, it is snapped to the nearest plan-free cell
   within 0.5 m; else the un-jittered candidate is used if it is itself plannable (it is never snapped); else the
   column is 'unreachable'.
4. Start: site_geom.start_points(floor)[k], snapped to the nearest plan-free cell.
5. robot.run_tour(grid, start, goals, seed = 1000 * floor index + k).
6. Acceptance of a captured column: among that column's candidate views, those with |position difference to the
   reached pose| <= 1.0 m and |heading difference| <= 30 deg; the one minimising position difference (m) + heading
   difference (deg) / 50 is chosen; none -> 'not_accepted'.
7. The crop-placement noise of an accepted capture is the robot's localization noise of that capture (dx, dy,
   dpsi_deg). selection.csv carries two variants: 'noise' (that noise) and 'zero' (0, 0, 0).
8. Before anything is written, no chosen (floor code, frame, key) may be one of the PhD's 103 sealed test crops
   (p0_common.test_crop_keys(p0_common.load_w6_items())); otherwise SystemExit and nothing is written.

Outputs (atomic: <path>.tmp then os.replace), all under work/out/cmp728/real/ by default:
  tours.json                     per floor and tour: start, goal order, per column record, totals, coverage, trajectory
                                 npz path; plus script/input sha256 and the parameters. The only time-dependent field
                                 is the top-level 'made'.
  selection.csv                  variant, floor_code, tour, key, column_id, view_item, frame, noise_dx, noise_dy,
                                 noise_dpsi_deg; rows for both variants (2 x the number of accepted captures).
  traj_<floor code>_tour<k>.npz  t, x, y, psi, v, omega of the tour (robot.run_tour 'trajectory').
  tour_<floor code>_tour<k>.png  plan, trajectory, goals, reached poses, chosen views; elements coloured by status.

CLI:  python -B scripts/cmp728/tours.py run [--out DIR] [--floors Kat_1,Kat_2] [--tours 0,1,2] [--no-plots]
      A subset of floors or tours (anything other than exactly Kat_1,Kat_2 and 0,1,2) is refused when the output
      folder is the default work/out/cmp728/real/ (SystemExit before anything runs): tours.json and selection.csv are
      rewritten whole, so a subset run there would silently shrink the selection the crop step reads. Subset runs need
      --out; in such a folder only the chosen tours' files are written and older traj/png files are left untouched.

Acceptance cannot fail with these parameters (a property of the design, not a measurement of the robot):
  the goal lies within 0.3 m (jitter) + 0.5 m (goal snap) of the best candidate's position, or exactly at it (the
  un-jittered fallback); a capture lies within robot.CAPTURE_POS = 0.10 m and robot.CAPTURE_HEAD_DEG = 2 deg of the
  goal; the goal heading differs from the best candidate's by at most 10 deg. So the best candidate itself is always
  within 0.9 m < 1.0 m and 12 deg < 30 deg of the reached pose, and every captured column is accepted. 'not_accepted'
  can only occur if these parameters change; the acceptance step chooses AMONG views, it never rejects here. 100 %
  acceptance must therefore not be reported as a result. tours.json 'acceptance_bound' records the bound and whether
  it holds (computed from the constants).

Path lengths (two quantities, two names):
  per column  path_length_m     the DRIVEN length of that leg: sum of |step| over trajectory rows traj_slice[0]..[1]
                                (robot.run_tour 'traj_slice'); per tour these add up to the totals value exactly
                                (up to float rounding), because the legs' slices tile the trajectory.
              planned_length_m  the robot's planned shortcut-polyline length of the leg (run_tour 'path_length'),
                                which sets the leg's time limit; a leg is driven a few cm shorter than planned
                                (arrival tolerance 0.05 m, pure pursuit cutting corners).
              traj_slice, t_start_s  the leg's first and last trajectory row and its start time, so trajectory rows can
                                be matched to columns.
  totals      path_length_m     the driven length of the whole tour trajectory (run_tour totals 'distance').

Public API:
  candidate_views(floor_code, elements=None) -> {key: [view dict sorted best first]}
  bim_score(view, center) -> float
  jitter(floor_index, k, col_index) -> (dx_m, dy_m, dpsi_deg)
  resolve_goal(grid, best, jit) -> (goal (x, y, psi_rad) or None, source str)
  accept(cands, reached_pose) -> (view, pos_diff_m, head_diff_deg) or None
  build_grid(floor) -> robot.OccupancyGrid
  run_one(grid, floor, k, cands, elements) -> (tour record dict, trajectory dict of numpy arrays, selection rows)
  sealed_crop_keys() -> frozenset of (floor code, frame, key)
  acceptance_bound() -> dict (the worst-case reached-to-best-candidate distance implied by the constants)
  run(out_dir=OUT_REAL, floors=FLOORS, tours=TOURS, plots=True) -> dict (the tours.json document)

Decisions where the task text is silent (each stated once here):
- Floor index: the 0-based position in FLOORS = ('Kat_1', 'Kat_2'), so robot seeds are 0, 1, 2 (Kat_1) and 1000,
  1001, 1002 (Kat_2). Column index: the 0-based position of the key in croprule.load_elements() order (the sheet_k13
  order with K13_1 dropped), the same order every per-column list here uses.
- Pose of a view: the stored full-precision R0 pose of views.json (real_frames.load_views 'pose_r0': x, y and
  heading); heading differences are wrapped to [-180, 180) deg and taken in absolute value.
- Jitter draw order from the per-column generator: u = rng.random() (radius r = 0.3 sqrt(u), uniform in area), then
  theta = rng.uniform(0, 2 pi), then dpsi = rng.uniform(-10, 10) deg. The generator is drawn for every column with a
  candidate, whether or not the goal is used, so a column's jitter depends only on (floor, k, column).
- 'Plannable' is robot.OccupancyGrid.is_plannable; snapping is OccupancyGrid.snap_to_free (nearest plan-free cell
  centre, ties in row-major order). The un-jittered fallback is the candidate pose itself, used only if it is
  plannable; it is not snapped (the task's order: jittered, jittered snapped within 0.5 m, un-jittered, unreachable).
  The goal heading always keeps its (jittered or un-jittered) value.
- Each accepted column records the chosen view's pose (view_pose: x, y, heading deg; the stored R0 pose the
  acceptance used), so the acceptance can be checked and plotted from tours.json alone.
- A view is a candidate only if real_frames.window_ok(item) holds (the D5 2 px zero-noise gate; geometry only, no
  image): write_crops refuses any other view, so choosing one would break the crop step. Currently no 2-6 m view
  fails it (the one known exception, 1d_C97_t0001.50, lies outside 2-6 m); the count is recorded in tours.json.
- A column with no candidate view gets status 'unreachable' with reason 'no candidate view at 2-6 m' (CONTRACTS fixes
  the status set to captured|timeout|unreachable|not_accepted); it is never sent to the robot. Columns whose goal
  cannot be resolved are 'unreachable' with reason 'goal not plannable ...' and are not sent either. Columns the robot
  marks unreachable or timed out keep the robot's status and reason.
- Status 'captured' in tours.json means captured by the robot AND accepted (a view was chosen); a robot capture with
  no acceptable view is 'not_accepted'.
- Start: run_tour receives the raw D4 start with snap_m = 1.0 (START_SNAP_M); it places the robot at the nearest
  plan-free cell within 1.0 m, which equals the unbounded nearest plan-free cell when that lies within 1.0 m (checked:
  ValueError otherwise). Goals passed to run_tour are already plannable, so run_tour's own goal snapping (also
  snap_m) never moves them (asserted). snap_m also sets the robot's re-snap radius after a timeout (r0 = 1.0 m).
- run_tour draws one localization noise triple per goal in the INPUT order of the goals passed (columns in column
  index order, unresolved columns left out), from default_rng(1000 * floor index + k).
- Coverage = accepted captures / 51 targets; also reported per columns with a candidate.
- Selection rows are ordered variant ('noise' then 'zero'), floor, tour, column index; floats are written with
  repr() (exact round trip), zero noise as 0.0.
- Trajectory npz files are not byte-deterministic (zip timestamps), so tours.json records the sha256 of the
  trajectory arrays' bytes (t, x, y, psi, v, omega in that order, float64, C order), not of the npz file.
- Paths in tours.json are repo-relative with forward slashes.
- p0_common is loaded by file path with importlib, as real_frames does (its import side effects are process-level
  only: os.environ.setdefault('KMP_DUPLICATE_LIB_OK'), sys.dont_write_bytecode, sys.stdout.reconfigure; it reads and
  writes no file at import). Nothing from the sealed set is printed or written.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import importlib.util
import io
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import croprule  # noqa: E402
import real_frames  # noqa: E402
import robot  # noqa: E402
import site_geom  # noqa: E402

ROOT = croprule.ROOT
OUT_REAL = os.path.join(ROOT, "work", "out", "cmp728", "real")
P0_COMMON = os.path.join(ROOT, "scripts", "p0_common.py")

FLOORS = ("Kat_1", "Kat_2")                      # floor index = position here (0-based)
TOURS = (0, 1, 2)
RES = 0.10
DIST_MIN, DIST_MAX = 2.0, 6.0                    # candidate distance band (m)
D_REF = 3.5                                      # preferred distance (m)
HALF_FOV_DEG = 44.5                              # bearing error normaliser (half the horizontal FOV)
VIS_WEIGHT = 2.0
JITTER_SEED = 20261128
JITTER_R = 0.3                                   # m, disk radius
JITTER_PSI_DEG = 10.0                            # +- deg
GOAL_SNAP_M = 0.5
START_SNAP_M = 1.0
ACCEPT_POS_M = 1.0
ACCEPT_HEAD_DEG = 30.0
HEAD_DEG_PER_M = 50.0                            # acceptance cost: pos (m) + head (deg) / 50
ROBOT_SEED_FLOOR = 1000
SELECTION_COLUMNS = ["variant", "floor_code", "tour", "key", "column_id", "view_item", "frame", "noise_dx",
                     "noise_dy", "noise_dpsi_deg"]
STATUSES = ("captured", "timeout", "unreachable", "not_accepted")


# ----------------------------------------------------------------------------------------------- helpers

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(path: str) -> str:
    """Repo-relative path with forward slashes."""
    return os.path.relpath(os.path.abspath(path), ROOT).replace(os.sep, "/")


def wrap_deg(a: float) -> float:
    """Wrap degrees to [-180, 180)."""
    return (float(a) + 180.0) % 360.0 - 180.0


def _atomic_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def floor_code(floor: str) -> str:
    return site_geom.FLOORS[floor]["code"]


# ----------------------------------------------------------------------------------------------- candidates

def bim_score(view: dict, center) -> float:
    """BIM-only ranking score of a view (lower is better): |dist_m - 3.5| + |wrap(bearing to the element centre -
    heading)| / 44.5 deg + 2 * (1 - vis_frac). The bearing is from the view's camera position to the element centre."""
    bearing = math.degrees(math.atan2(float(center[1]) - view["y"], float(center[0]) - view["x"]))
    return (abs(view["dist_m"] - D_REF) + abs(wrap_deg(bearing - view["heading_deg"])) / HALF_FOV_DEG
            + VIS_WEIGHT * (1.0 - view["vis_frac"]))


def candidate_views(fcode: str, elements: dict | None = None) -> dict:
    """{key: [view, ...]} for every target key (empty list when none), sorted by (bim_score, item). A view dict holds
    only what the robot may use: item, frame, key, floor_code, x, y, heading_deg (stored R0 pose), dist_m, vis_frac,
    score. Views failing real_frames.window_ok are dropped (module docstring); their count is left in the function
    attribute candidate_views.n_window_fail after each call."""
    elements = croprule.load_elements() if elements is None else elements
    out = {k: [] for k in elements}
    n_fail = 0
    for r in real_frames.load_views():
        if r["floor"] != fcode or r["key"] not in elements:
            continue
        if not (DIST_MIN <= float(r["dist_m"]) <= DIST_MAX):
            continue
        if not real_frames.window_ok(r["item"]):
            n_fail += 1
            continue
        p = r["pose_r0"]
        v = {"item": r["item"], "frame": r["frame"], "key": r["key"], "floor_code": fcode, "x": float(p["x"]),
             "y": float(p["y"]), "heading_deg": float(p["heading_deg"]), "dist_m": float(r["dist_m"]),
             "vis_frac": float(r["vis_frac"])}
        v["score"] = bim_score(v, elements[r["key"]]["center"])
        out[r["key"]].append(v)
    for k in out:
        out[k].sort(key=lambda v: (v["score"], v["item"]))
    candidate_views.n_window_fail = n_fail
    return out


candidate_views.n_window_fail = 0


# ----------------------------------------------------------------------------------------------- goals

def jitter(floor_index: int, k: int, col_index: int) -> tuple[float, float, float]:
    """(dx m, dy m, dpsi deg) from default_rng([20261128, floor index, k, column index]): r = 0.3 sqrt(u) with
    u = rng.random(), theta = rng.uniform(0, 2 pi), dpsi = rng.uniform(-10, 10)."""
    rng = np.random.default_rng([JITTER_SEED, int(floor_index), int(k), int(col_index)])
    r = JITTER_R * math.sqrt(float(rng.random()))
    th = float(rng.uniform(0.0, 2.0 * math.pi))
    dpsi = float(rng.uniform(-JITTER_PSI_DEG, JITTER_PSI_DEG))
    return r * math.cos(th), r * math.sin(th), dpsi


def resolve_goal(grid, best: dict, jit) -> tuple:
    """((x, y, psi rad), source) or (None, 'unresolved'). Order (the task's rule): the jittered goal if plannable
    ('jittered'); else the jittered goal snapped to the nearest plan-free cell within 0.5 m ('jittered_snapped'); else
    the un-jittered candidate if it is itself plannable ('unjittered'; it is NOT snapped); else 'unresolved'. The
    heading is never snapped."""
    dx, dy, dpsi = jit
    xy = np.array([best["x"] + dx, best["y"] + dy], float)
    psi = math.radians(wrap_deg(best["heading_deg"] + dpsi))
    if grid.is_plannable(xy):
        return (float(xy[0]), float(xy[1]), psi), "jittered"
    q = grid.snap_to_free(xy, GOAL_SNAP_M)
    if q is not None:
        return (float(q[0]), float(q[1]), psi), "jittered_snapped"
    xy0 = np.array([best["x"], best["y"]], float)
    if grid.is_plannable(xy0):
        return (float(xy0[0]), float(xy0[1]), math.radians(wrap_deg(best["heading_deg"]))), "unjittered"
    return None, "unresolved"


def accept(cands: list, reached_pose) -> tuple | None:
    """(view, pos_diff_m, head_diff_deg) of the acceptable candidate with the least pos + head / 50, ties broken by
    item; None when no candidate lies within 1.0 m and 30 deg of the reached pose (x, y, psi rad)."""
    rx, ry, rpsi = (float(v) for v in reached_pose)
    rdeg = math.degrees(rpsi)
    best = None
    for v in cands:
        pd = math.hypot(v["x"] - rx, v["y"] - ry)
        hd = abs(wrap_deg(v["heading_deg"] - rdeg))
        if pd <= ACCEPT_POS_M and hd <= ACCEPT_HEAD_DEG:
            key = (pd + hd / HEAD_DEG_PER_M, v["item"])
            if best is None or key < best[0]:
                best = (key, v, pd, hd)
    return None if best is None else (best[1], best[2], best[3])


# ----------------------------------------------------------------------------------------------- tours

def build_grid(floor: str):
    """The planning grid of a floor: slab outline boundary, site_geom obstacles, 0.10 m."""
    return robot.OccupancyGrid(site_geom.obstacles(floor), site_geom.slab_outline(floor), res=RES)


def _nearest_free_unbounded(grid, xy):
    """Distance to the nearest plan-free cell centre (0 when xy itself is plannable)."""
    if grid.is_plannable(xy):
        return 0.0
    rr, cc = np.nonzero(grid.plan_free)
    P = grid.cell_to_world(np.stack([rr, cc], -1))
    return float(np.hypot(*(P - np.asarray(xy, float)).T).min())


def run_one(grid, floor: str, k: int, cands: dict, elements: dict):
    """One tour: (record for tours.json, trajectory arrays, selection rows of the 'noise' variant)."""
    fi = FLOORS.index(floor)
    fcode = floor_code(floor)
    keys = list(elements)
    sp = site_geom.start_points(floor)[k]
    d_free = _nearest_free_unbounded(grid, (sp["x"], sp["y"]))
    if d_free > START_SNAP_M:
        raise ValueError("%s start %s: nearest plan-free cell %.3f m > %.1f m" % (floor, sp["name"], d_free,
                                                                                  START_SNAP_M))
    cols, goals = {}, []
    for ci, key in enumerate(keys):
        cid = "%s_%s" % (fcode, key)
        c = cands[key]
        rec = {"column_index": ci, "key": key, "status": "unreachable", "reason": None, "n_candidates": len(c),
               "best_candidate": None, "jitter": None, "goal_source": None, "goal": None, "reached": None,
               "view_item": None, "frame": None, "view_pose": None, "pos_diff_m": None, "head_diff_deg": None,
               "path_length_m": None, "planned_length_m": None, "traj_slice": None, "t_start_s": None,
               "time_s": None, "collisions": 0, "min_clearance_m": None, "noise": None}
        cols[cid] = rec
        if not c:
            rec["reason"] = "no candidate view at %.0f-%.0f m" % (DIST_MIN, DIST_MAX)
            continue
        best = c[0]
        jit = jitter(fi, k, ci)
        rec["best_candidate"] = {"item": best["item"], "pose": [best["x"], best["y"], best["heading_deg"]],
                                 "score": best["score"]}
        rec["jitter"] = {"dx_m": jit[0], "dy_m": jit[1], "dpsi_deg": jit[2]}
        g, src = resolve_goal(grid, best, jit)
        rec["goal_source"] = src
        if g is None:
            rec["reason"] = "goal not plannable (jittered and un-jittered, no plan-free cell within %.1f m)" % (
                GOAL_SNAP_M)
            continue
        rec["goal"] = [g[0], g[1], math.degrees(g[2])]
        goals.append({"id": cid, "x": g[0], "y": g[1], "psi": g[2]})
    res = robot.run_tour(grid, (sp["x"], sp["y"], sp["psi"]), goals, seed=ROBOT_SEED_FLOOR * fi + k,
                         snap_m=START_SNAP_M)
    if abs(res["start_snap_m"] - d_free) > 1e-9:
        raise AssertionError("run_tour start snap %.6f != nearest free %.6f" % (res["start_snap_m"], d_free))
    sel = []
    tx, ty = np.asarray(res["trajectory"]["x"], float), np.asarray(res["trajectory"]["y"], float)
    for r in res["goals"]:
        rec = cols[r["id"]]
        gu = r["goal_used"]
        if gu is not None and (abs(gu[0] - r["goal_pose"][0]) > 1e-12 or abs(gu[1] - r["goal_pose"][1]) > 1e-12):
            raise AssertionError("run_tour moved a plannable goal: %s" % r["id"])
        driven = None
        if r["traj_slice"] is not None:
            a, b = (int(i) for i in r["traj_slice"])
            driven = float(np.hypot(np.diff(tx[a:b + 1]), np.diff(ty[a:b + 1])).sum())
        rec.update(status=r["status"], reason=r["reason"], path_length_m=driven, planned_length_m=r["path_length"],
                   traj_slice=None if r["traj_slice"] is None else [int(i) for i in r["traj_slice"]],
                   t_start_s=r["t_start"], time_s=r["time"], collisions=int(r["collisions"]),
                   min_clearance_m=r["min_clearance"])
        if r["reached_pose"] is not None:
            x, y, p = r["reached_pose"]
            rec["reached"] = [float(x), float(y), math.degrees(float(p))]
        if r["status"] != "captured":
            continue
        rec["noise"] = dict(r["noise"])
        a = accept(cands[rec["key"]], r["reached_pose"])
        if a is None:
            rec["status"] = "not_accepted"
            rec["reason"] = "no candidate view within %.1f m and %.0f deg of the reached pose" % (ACCEPT_POS_M,
                                                                                                 ACCEPT_HEAD_DEG)
            continue
        v, pd, hd = a
        rec.update(view_item=v["item"], frame=v["frame"], view_pose=[v["x"], v["y"], v["heading_deg"]],
                   pos_diff_m=pd, head_diff_deg=hd)
        sel.append({"variant": "noise", "floor_code": fcode, "tour": k, "key": rec["key"], "column_id": r["id"],
                    "view_item": v["item"], "frame": v["frame"], "noise_dx": r["noise"]["dx"],
                    "noise_dy": r["noise"]["dy"], "noise_dpsi_deg": r["noise"]["dpsi_deg"],
                    "_ci": rec["column_index"]})
    counts = {s: sum(c["status"] == s for c in cols.values()) for s in STATUSES}
    n_cand = sum(c["n_candidates"] > 0 for c in cols.values())
    frames = sorted({c["frame"] for c in cols.values() if c["frame"]})
    n_best = sum(c["view_item"] is not None and c["view_item"] == c["best_candidate"]["item"] for c in cols.values())
    rt = res["totals"]
    record = {
        "floor": floor, "floor_code": fcode, "tour": k, "robot_seed": res["seed"],
        "start": {"name": sp["name"], "frame": sp["frame"], "raw": [sp["x"], sp["y"], math.degrees(sp["psi"])],
                  "used": [res["start"][0], res["start"][1], math.degrees(res["start"][2])],
                  "snap_m": res["start_snap_m"], "collision": res["start_collision"]},
        "goal_order": list(res["order"]),
        "columns": cols,
        "totals": {"n_columns": len(cols), "n_with_candidate": n_cand, "n_goals_sent": len(goals),
                   "status_counts": counts, "robot_captured": rt["captured"], "robot_timeout": rt["timeout"],
                   "robot_unreachable": rt["unreachable"], "collisions": rt["collisions"], "time_s": rt["time"],
                   "path_length_m": rt["distance"], "distinct_frames": len(frames),
                   "chosen_view_is_best_candidate": n_best},
        "coverage": {"accepted_over_targets": counts["captured"] / len(cols),
                     "accepted_over_with_candidate": counts["captured"] / n_cand if n_cand else 0.0},
        "trajectory": None,
        "robot_script_sha256": res["script_sha256"],
        "robot_params": res["params"],
    }
    return record, res["trajectory"], sel, res


def sealed_crop_keys() -> frozenset:
    """{(floor code, frame, key)} of the PhD's 103 sealed test crops (never printed)."""
    spec = importlib.util.spec_from_file_location("p0_common", P0_COMMON)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return frozenset(mod.test_crop_keys(mod.load_w6_items()))


def _traj_sha256(traj: dict) -> str:
    h = hashlib.sha256()
    for k in ("t", "x", "y", "psi", "v", "omega"):
        h.update(np.ascontiguousarray(traj[k], dtype=np.float64).tobytes())
    return h.hexdigest()


def _write_npz(path: str, traj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        np.savez(f, **{k: np.asarray(traj[k], np.float64) for k in ("t", "x", "y", "psi", "v", "omega")})
    os.replace(path + ".tmp", path)


def _selection_bytes(rows) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=SELECTION_COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: (repr(float(r[c])) if c.startswith("noise_") else r[c]) for c in SELECTION_COLUMNS})
    return buf.getvalue().encode("utf-8")


def _inputs_sha256() -> dict:
    paths = [croprule.VIEWS, croprule.SHEET, site_geom.PLAN_K3, site_geom.DECLARED_S4A, croprule.POSES["1d"],
             croprule.POSES["2d"], croprule.SFM["1d"], croprule.SFM["2d"], "work/out/w6_columns/zoom/items.json"]
    return {p: sha256_file(os.path.join(ROOT, p)) for p in paths}


def _code_sha256() -> dict:
    return {rel(p): sha256_file(p) for p in (os.path.abspath(__file__), robot.__file__, site_geom.__file__,
                                             croprule.__file__, real_frames.__file__, P0_COMMON)}


# ----------------------------------------------------------------------------------------------- plot

STATUS_COLOR = {"captured": "#1a9850", "not_accepted": "#fdae61", "timeout": "#7b3294", "unreachable": "#d7191c"}


def plot_tour_png(grid, floor: str, record: dict, traj: dict, elements: dict, png_path: str) -> str:
    """Plan plot of one tour (matplotlib Agg, atomic): occupied cells dark, inflation band light, elements filled by
    status (green captured, orange not_accepted, purple timeout, red unreachable, grey hatched no candidate),
    trajectory blue, goal poses orange arrows, reached poses black arrows, chosen view positions as cyan dots linked
    to the reached pose, raw start hollow star and start used red star."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Polygon as MPoly
    from matplotlib.lines import Line2D

    img = np.zeros(grid.shape, np.uint8)
    img[~grid.plan_free] = 1
    img[grid.occ] = 2
    ext = [grid.origin[0], grid.origin[0] + grid.shape[1] * grid.res,
           grid.origin[1], grid.origin[1] + grid.shape[0] * grid.res]
    fig, ax = plt.subplots(figsize=(18, 9.5))
    ax.imshow(img, origin="lower", extent=ext, cmap=ListedColormap(["#ffffff", "#f1e6cf", "#555555"]), vmin=0, vmax=2,
              interpolation="nearest")
    for cid, c in record["columns"].items():
        e = elements[c["key"]]
        nocand = c["n_candidates"] == 0
        ax.add_patch(MPoly(e["corners"], closed=True, fc="#bbbbbb" if nocand else STATUS_COLOR[c["status"]],
                           ec="k", lw=0.6, hatch="xx" if nocand else None, zorder=3))
        ax.text(e["center"][0], e["center"][1] + 0.35, c["key"], fontsize=5, ha="center", zorder=6)
    ax.plot(traj["x"], traj["y"], "-", color="#2166ac", lw=0.9, zorder=4)
    al = 0.45
    for c in record["columns"].values():
        if c["goal"] is not None:
            gx, gy, gd = c["goal"]
            ax.arrow(gx, gy, al * math.cos(math.radians(gd)), al * math.sin(math.radians(gd)), color="#e66101",
                     width=0.025, head_width=0.15, length_includes_head=True, zorder=5)
        if c["reached"] is not None and c["status"] in ("captured", "not_accepted"):
            x, y, d = c["reached"]
            ax.arrow(x, y, al * math.cos(math.radians(d)), al * math.sin(math.radians(d)), color="k", width=0.02,
                     head_width=0.13, length_includes_head=True, zorder=5)
        if c["status"] in ("timeout", "unreachable") and c["goal"] is not None:
            ax.plot(c["goal"][0], c["goal"][1], "x", color="#d7191c", ms=8, mew=2, zorder=6)
    # chosen views (positions) linked to the reached pose; grey dotted line: reached pose -> inspected column
    for c in record["columns"].values():
        if c["view_item"] is not None:
            e = elements[c["key"]]["center"]
            ax.plot([c["reached"][0], e[0]], [c["reached"][1], e[1]], ":", color="#888888", lw=0.6, zorder=4)
            vx, vy = c["view_pose"][0], c["view_pose"][1]
            ax.plot([c["reached"][0], vx], [c["reached"][1], vy], "-", color="#00a6d6", lw=0.8, zorder=5)
            ax.plot(vx, vy, "o", color="#00a6d6", ms=3, zorder=6)
    s = record["start"]
    ax.plot(s["used"][0], s["used"][1], "*", color="#d7191c", ms=15, zorder=7)
    if s["snap_m"] > 0:
        ax.plot(s["raw"][0], s["raw"][1], "*", mfc="none", mec="#d7191c", ms=15, zorder=7)
        ax.plot([s["raw"][0], s["used"][0]], [s["raw"][1], s["used"][1]], ":", color="#d7191c", zorder=7)
    t = record["totals"]
    sc = t["status_counts"]
    ax.set_title("%s (%s) tour %d, start %s, robot seed %d: captured+accepted %d, not_accepted %d, timeout %d, "
                 "unreachable %d (no candidate %d) of %d; coverage %.3f\npath %.1f m, time %.0f s, collisions %d, "
                 "distinct frames %d" % (floor, record["floor_code"], record["tour"], s["name"], record["robot_seed"],
                                         sc["captured"], sc["not_accepted"], sc["timeout"], sc["unreachable"],
                                         t["n_columns"] - t["n_with_candidate"], t["n_columns"],
                                         record["coverage"]["accepted_over_targets"], t["path_length_m"],
                                         t["time_s"], t["collisions"], t["distinct_frames"]), fontsize=9)
    handles = [Patch(fc=STATUS_COLOR[k], ec="k", label=k) for k in STATUSES]
    handles += [Patch(fc="#bbbbbb", ec="k", hatch="xx", label="no candidate"),
                Line2D([], [], color="#2166ac", label="trajectory"),
                Line2D([], [], color="#e66101", marker=">", ls="", label="goal pose"),
                Line2D([], [], color="k", marker=">", ls="", label="reached pose"),
                Line2D([], [], color="#00a6d6", marker="o", label="chosen view position"),
                Line2D([], [], color="#d7191c", marker="*", ls="", ms=10, label="start used (hollow: raw)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    fig.savefig(png_path + ".tmp", dpi=120, bbox_inches="tight", format="png")
    plt.close(fig)
    os.replace(png_path + ".tmp", png_path)
    return png_path


# ----------------------------------------------------------------------------------------------- run

def acceptance_bound() -> dict:
    """The worst-case distance from the reached pose to the best candidate implied by the constants (module
    docstring): position JITTER_R + GOAL_SNAP_M + robot.CAPTURE_POS, heading JITTER_PSI_DEG + robot.CAPTURE_HEAD_DEG,
    and whether that is inside the acceptance rule (then 'not_accepted' cannot occur)."""
    pos = JITTER_R + GOAL_SNAP_M + robot.CAPTURE_POS
    head = JITTER_PSI_DEG + robot.CAPTURE_HEAD_DEG
    return {"max_pos_to_best_m": pos, "max_head_to_best_deg": head, "accept_pos_m": ACCEPT_POS_M,
            "accept_head_deg": ACCEPT_HEAD_DEG,
            "not_accepted_possible": not (pos <= ACCEPT_POS_M and head <= ACCEPT_HEAD_DEG),
            "note": "100 % acceptance of captured columns follows from these parameters; it is not a measurement"}


def run(out_dir: str = OUT_REAL, floors=FLOORS, tours=TOURS, plots: bool = True) -> dict:
    """Run every (floor, tour), check the sealed set, then write tours.json, selection.csv, the trajectory npz files
    and (optionally) the plots, atomically. Returns the tours.json document. A subset of floors or tours into the
    default folder OUT_REAL is refused (SystemExit, nothing run or written; module docstring 'CLI')."""
    if (tuple(floors), tuple(tours)) != (FLOORS, TOURS) and os.path.abspath(out_dir) == os.path.abspath(OUT_REAL):
        raise SystemExit("refused: a subset run (floors %s, tours %s) into %s would replace the full tours.json and "
                         "selection.csv; give --out" % (list(floors), list(tours), rel(OUT_REAL)))
    elements = croprule.load_elements()
    doc = {"made": None, "script_sha256": sha256_file(os.path.abspath(__file__)), "code_sha256": _code_sha256(),
           "inputs_sha256": _inputs_sha256(),
           "params": {"res": RES, "dist_band_m": [DIST_MIN, DIST_MAX], "d_ref_m": D_REF,
                      "half_fov_deg": HALF_FOV_DEG, "vis_weight": VIS_WEIGHT, "jitter_seed": JITTER_SEED,
                      "jitter_r_m": JITTER_R, "jitter_psi_deg": JITTER_PSI_DEG, "goal_snap_m": GOAL_SNAP_M,
                      "start_snap_m": START_SNAP_M, "accept_pos_m": ACCEPT_POS_M,
                      "accept_head_deg": ACCEPT_HEAD_DEG, "head_deg_per_m": HEAD_DEG_PER_M,
                      "robot_seed": "%d * floor index + k" % ROBOT_SEED_FLOOR, "floors": list(FLOORS)},
           "acceptance_bound": acceptance_bound(),
           "path_length_definitions": {"column.path_length_m": "driven leg length over traj_slice rows",
                                       "column.planned_length_m": "planned shortcut-polyline length of the leg",
                                       "totals.path_length_m": "driven length of the whole tour trajectory"},
           "run_scope": {"floors": list(floors), "tours": list(tours)},
           "floors": {}, "summary": {}}
    sel, pending = [], []
    for floor in floors:
        fcode = floor_code(floor)
        grid = build_grid(floor)
        cands = candidate_views(fcode, elements)
        doc["floors"][floor] = {"floor_code": fcode, "n_candidate_views": sum(len(v) for v in cands.values()),
                                "n_window_gate_dropped": candidate_views.n_window_fail, "tours": {}}
        for k in tours:
            record, traj, s, res = run_one(grid, floor, k, cands, elements)
            npz = os.path.join(out_dir, "traj_%s_tour%d.npz" % (fcode, k))
            record["trajectory"] = {"path": rel(npz), "n_rows": int(len(traj["t"])), "arrays_sha256": _traj_sha256(traj)}
            doc["floors"][floor]["tours"]["tour%d" % k] = record
            sel.extend(s)
            pending.append((grid, floor, record, traj, npz, os.path.join(out_dir, "tour_%s_tour%d.png" % (fcode, k))))
    # sealed check before anything is written
    sealed = sealed_crop_keys()
    hits = sum((r["floor_code"], r["frame"], r["key"]) in sealed for r in sel)
    if hits:
        raise SystemExit("refused: %d chosen views are sealed PhD test crops; nothing written" % hits)
    noise = sorted(sel, key=lambda r: (FLOORS.index(next(f for f in FLOORS if floor_code(f) == r["floor_code"])),
                                       r["tour"], r["_ci"]))
    zero = [dict(r, variant="zero", noise_dx=0.0, noise_dy=0.0, noise_dpsi_deg=0.0) for r in noise]
    rows = noise + zero
    frames_all = sorted({(r["floor_code"], r["frame"]) for r in noise})
    allrec = [t for f in doc["floors"].values() for t in f["tours"].values()]
    doc["summary"] = {
        "n_tours": len(allrec), "accepted_captures": len(noise), "selection_rows": len(rows),
        "distinct_frames": len(frames_all),
        "distinct_frames_per_floor": {f: sum(fc == floor_code(f) for fc, _ in frames_all) for f in floors},
        "distinct_columns_accepted": len({r["column_id"] for r in noise}),
        "status_counts": {s: sum(t["totals"]["status_counts"][s] for t in allrec) for s in STATUSES},
        "path_length_m": sum(t["totals"]["path_length_m"] for t in allrec),
        "time_s": sum(t["totals"]["time_s"] for t in allrec),
        "collisions": sum(t["totals"]["collisions"] for t in allrec),
        "coverage": {"%s_tour%d" % (t["floor_code"], t["tour"]): t["coverage"]["accepted_over_targets"]
                     for t in allrec},
        "sealed_overlap": 0}
    os.makedirs(out_dir, exist_ok=True)
    for grid, floor, record, traj, npz, png in pending:
        _write_npz(npz, traj)
        if plots:
            plot_tour_png(grid, floor, record, traj, elements, png)
    _atomic_bytes(os.path.join(out_dir, "selection.csv"), _selection_bytes(rows))
    doc["selection_sha256"] = hashlib.sha256(_selection_bytes(rows)).hexdigest()
    doc["made"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    _atomic_bytes(os.path.join(out_dir, "tours.json"),
                  json.dumps(robot.to_jsonable(doc), indent=1, ensure_ascii=False).encode("utf-8"))
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--out", default=OUT_REAL)
    ap.add_argument("--floors", default=",".join(FLOORS))
    ap.add_argument("--tours", default=",".join(str(t) for t in TOURS))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    floors = tuple(f for f in a.floors.split(",") if f)
    tours = tuple(int(t) for t in a.tours.split(",") if t != "")
    for f in floors:
        if f not in FLOORS:
            raise SystemExit("unknown floor %s" % f)
    for t in tours:
        if t not in TOURS:
            raise SystemExit("tour must be one of %s" % (TOURS,))
    doc = run(os.path.abspath(a.out), floors, tours, plots=not a.no_plots)
    s = doc["summary"]
    print(json.dumps(robot.to_jsonable(s), indent=1))
    for f, fd in doc["floors"].items():
        for name, t in fd["tours"].items():
            print("%s %s start=%s coverage=%.3f status=%s path=%.1f m time=%.0f s collisions=%d frames=%d"
                  % (f, name, t["start"]["name"], t["coverage"]["accepted_over_targets"],
                     t["totals"]["status_counts"], t["totals"]["path_length_m"], t["totals"]["time_s"],
                     t["totals"]["collisions"], t["totals"]["distinct_frames"]))


if __name__ == "__main__":
    main()
