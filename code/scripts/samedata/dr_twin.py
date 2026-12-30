"""Twin test of the drone policies: the 11 Nov storey-2 Gauss twin as the world of the real test.

Plan docs/superpowers/plans/2026-12-20-drone-autonomy.md (Task 4); protocol addendum C
docs/superpowers/specs/2026-12-20-lockin-protocol-addC.md (section 10, "Real test").

  reference                       twin scans at walk poses every 1.0 m -> drone/twin/reference_counts/ (GPU, R11)
  run --policy greedy|hybrid|e2e [--seed S] --out NAME   navigation and views -> drone/twin/<NAME>/          (GPU)
  label --run NAME                            three-seed Qwen3-VL-4B -> drone/twin/<NAME>/labels.json         (GPU)

(drone/ = work/out/samedata/drone.) Every GPU command runs vlm_baseline.gpu_check first and stops when another GPU job
is running. Outputs are written once ("xb"); an existing output stops the command. Nobody views a render or a crop:
code reads them, results are numbers. Imported read-only: scripts/cmp728 (croprule, gs_render, robot, vlm_baseline),
scripts/register_sfm.py, realtest_loc, r2_qwen3vl, lockin_progress, realtest_score3, dr_world and (run only) the
Task 2-3 modules dr_env / dr_policies.

Public API (plan frame metres; angles in radians unless a name ends in _deg):
    TwinFrame(W, z_floor, s, theta, t): plan_to_twin(x, y, h, yaw, pitch=0, roll=0) -> (R_wc, t_wc),
        plan_points_to_twin(P), twin_points_to_plan(X), height_of(X), plan_rotation()
    load_registration(clip, plan, tag) -> (reg, sfm); frame_from_registration(reg, sfm) -> TwinFrame
    twin_camera(cam) -> croprule.Camera (pinhole)
    alpha_rule(alpha_box), occlusion_rule(depth_m_box, d_col), view_geometry(cam, column, xy, ...)
    take_view(scene, frame, cam, column, xy, ...) -> dict | None
    face_camera(), render_faces(...), beams_from_faces(faces, s, ...), twin_scan(scene, frame, xy, h) ->
        (ranges (360,), reliable (360,) bool), masked_ranges(ranges, reliable)
    count_scan(template, h, m, xy, ranges), scan_counts(template, poses, scans) -> (h, m), count_state(h, m,
        prior_occ, free_prior) -> state, walk_corridor(template, walk) -> mask, reference_from_counts(template,
        prior_occ, h, m, free_prior) -> (OccupancyGrid, state), CountingMap(template, prior_occ) (R11)
    reference_from_scans(template, prior_occ, poses, scans, walk=None) -> (OccupancyGrid, state), reference_map(...)
    walk_poses(xy), formwork_band(corners, band), bim_columns_of(storey), twin_storey(reg, els) -> (Storey, walk),
        choose_start(reference, walk)
    candidate_check(reference, storey), twin_hits(template, poses, scans), hits_near_columns(template, hits, storey)
    TwinWorld(storey, reference, scan_fn, view_fn): context manager that runs the Task 2-3 episode code on the twin
    run_twin(...), fuse_labels(views, probs_by_seed, truth, columns=None)

Rulings (where the plan leaves a choice; each the simplest one a reviewer can check):
R1  Frame. W = register_sfm.frame_from_gravity(gravity_from_cameras(R_cw of every sfm.json pose, sorted by name)),
    as in the placement step; z_floor = median gravity-frame camera height - cam_h_m / s. plan_to_twin inverts
    the placement exactly: p_xy = R_theta^T (xy - t) / s, p_z = z_floor + h / s, C = W^T p,
    R_wc = cam_matrix(yaw, pitch, roll) Rz(theta) W, t_wc = -R_wc C. So twin camera coordinates are the plan camera
    coordinates divided by s: pixels agree exactly and twin depth x s is metres.
R2  Camera. Pinhole from the first four OPENCV parameters of sfm.json, 1920 x 1080, no distortion (lockin_twins R3).
    Box and window by the frozen crop rule (croprule.silhouette_points at Z_LEVELS, window_of), centre = vertex mean
    as realtest_loc.targets; crop = the window clipped to the frame (realtest_loc.cmd_select), JPEG q95 (RGB render
    rounded to uint8 as gs_render.to_uint8). Only that clipped window is rendered (a window render equals the crop of
    the full render, gs_render).
R3  View rules. Box = bounding box of the silhouette points; box pixels = the pixels it overlaps, clipped to the
    frame (no pixel: not in frame). Alpha rule: median alpha over the box pixels >= 0.9 (checked first). Occlusion
    rule: d_col = the smallest camera depth of the column prism (footprint corners at Z_LEVELS); a box pixel is
    nearer when its depth x s is > 0 and < d_col - 0.3 m; the view counts when at most 20 % of the box pixels are
    nearer. Zero depth (nothing rendered) is never nearer: such pixels have low alpha and the alpha rule covers them.
R4  Twin scan. Four renders at plan yaw 0, 90, 180, 270 deg, pitch 0, 180 x 32 px, fx = fy = 90 (90 deg wide, band
    +-10.1 deg about the horizon). Pixel horizontal range = depth x s x sqrt(1 + xn^2). Beam k (k deg) collects the
    pixel columns whose azimuth is within half a beam spacing (0.5 deg) of it. Range = smallest horizontal range
    over its pixels with alpha >= 0.5 and depth > 0, capped at 6 m; reliable when the median alpha over its pixels
    is >= 0.5. Unreliable beams go to the online map as NaN, which dr_world.OnlineMap.update skips: they mark no
    cell free and none occupied (a twin hole never becomes free space).
R5  Reference map (collision reference). Grid of the twin storey (outline below; BIM columns and walls occupied).
    Walk poses in time order, one kept when it is 1.0 m from the last kept one; a twin scan at each at 1.31 m. A cell
    is free only when a reliable beam crossed it; hit cells, prior cells and cells never seen reliably are occupied.
    R11 replaces "hit cells are occupied" by hit and pass counts and adds the walk corridor.
R6  Storey. Outline = the largest piece of the union of 1.5 m discs around the registered walk (holes ignored), as
    robot_tours.load_storey; targets = the 45 IfcColumn elements of side A Level4 (ids = guids); the 20
    IfcWallStandardCase elements are obstacles. Start = the first walk pose (time order) that snaps within 1.0 m to a
    plan-free reference cell in the reference's largest connected plan-free region; other poses are skipped.
R7  Episode adapter (TwinWorld, run only). The plan's Episode(storey, budget) is used unchanged: the reference map is
    put in the storey's true-grid cache (dr_world.true_grid returns it), and while the context is open the names
    scan and valid_view in dr_world, dr_env, dr_policies and dr_train are swapped: a scan on the reference is a twin
    scan at 1.31 m (unreliable beams NaN, cached per pose to 1 mm); valid_view on the reference keeps the plan rule
    and, at the pose of the last twin scan (the drone's pose), adds take_view's alpha and occlusion rules (one render
    per column and pose, cached). Candidate poses elsewhere get the plan rule only (no render). After the episode,
    a view the gate did not see is rendered then and counts only if it passes (gated_in_episode false). A run whose
    episode never called the swapped scan or valid_view stops with an error (the Task 2-3 code bypassed them).
    The gate renders with the column's BIM corners (R9), and a refused pose prunes the candidates (R10).
R8  Labels. Per view the three seeds' class probabilities are averaged; fused label = top class of the mean over the
    column's counted views, single-view label = top class of its first counted view; a tie within 1e-9 gives no label
    and counts wrong (lockin_progress R4); a view missing from a seed's output or all zero is left out (R5). Truth =
    lockin_progress.element_truth over bim_s2 rows and the user's labels (last answer); accuracy among the storey's
    columns with truth, and among those viewed.
R9  Formwork band for line of sight (fix round; awaits the user's ruling before any run). The twin surface of a
    column in formwork lies up to 0.1 m outside its BIM footprint (PAD_M of the placement step), and the reference map
    marks every twin hit occupied, so dr_world.line_of_sight would meet the formwork one cell before the column's own
    cells and refuse every view. The twin storey's columns are therefore the BIM footprints dilated by LOS_BAND_M =
    0.2 m (formwork plus one 0.1 m cell, mitred corners, same centre, so the 1.0-4.0 m rule is unchanged): line of
    sight, candidates, the BIM prior and the reference template use them (the prior is 0.2 m more conservative).
    take_view keeps the BIM corners (storey.meta['bim_columns']) for the box, window and d_col. The reference
    records per column the candidate count on the reference and the twin hit cells within 0.3 m of the BIM
    footprint; run stops when more than half of the columns have no candidate.
R10 Refused poses (fix round). When the twin rules refuse (column, pose), the column's candidates within PRUNE_M =
    0.25 m (dr_env.REACH_M) of that pose are removed from every Episode on the reference opened inside TwinWorld
    (ep.cands, the same object as dr_env's cached view_candidates) and ep.open[column] is recomputed with
    Episode._further. A policy that flies to the nearest candidate therefore never returns to a refused viewpoint
    (no zero-move loop), and the +2 ("no further valid view is reachable") follows the twin. Episode.reachable and
    so the unreachable count keep the plan-rule candidates of the start. The arrays are restored on exit.
R11 Hit and pass counts (fix round 2; the brief calls it "Fix R10", but R10 above already names the refused-pose
    rule; awaits the user's ruling before any run). dr_world.OnlineMap marks a cell occupied for good as soon as one
    beam ends in it. Gauss-twin floaters near the camera path end such single beams, so in the first reference of the
    11 Nov twin 358 of the 481 walk-pose cells ended occupied, 1 cell was plan-free and no column had a candidate.
    Reference map: over all walk-pose scans (reliable beams only; NaN beams count nothing) h = beams ending in a
    cell and m = beams passing through it, one count per beam, by OnlineMap.update's traversal and hit rule. A cell
    is occupied when h >= HIT_MIN = 2 and h >= m, free when m >= 1 and it is not occupied, unknown otherwise; prior
    cells (outside the outline, BIM bands of R9, walls) stay occupied. Walk corridor: a cell whose centre lies within
    CORRIDOR_M = 0.30 m of the walk polyline (the camera carrier walked there) is free unless it is a prior cell. The
    polyline joins the reference walk poses in time order, but only poses at most WALK_GAP_M = 2.0 m apart (twice the
    pose spacing), so a registration gap is not bridged (the 11 Nov walk has two, 7.5 and 10.8 m); a pose with no
    such neighbour gets a disc. As in R5 the reference is occupied wherever the state is not free. Online map in the
    twin runs: TwinWorld swaps dr_world.OnlineMap so that an Episode's map on the reference is a CountingMap, the same
    counts and rule over the drone's own scans with the BIM prior and no walk corridor (the drone is given BIM only),
    so a floater seen by one beam does not block planning. A cell of a CountingMap can go back from occupied to free;
    its grid cache follows every change of the occupied mask. reference.npz keeps its keys and adds h and m; the
    reference is written to drone/twin/reference_counts/ in format drone-twin-reference/2 (the first reference stays
    in drone/twin/reference/ as the record) and run refuses any other format.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))
sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))

import croprule as CR  # noqa: E402
import dr_world as W  # noqa: E402

# ------------------------------------------------------------------------------------------------ constants
CLIP, PLAN, TAG = "S2K2w", "A_Level4", "_cloud"
CAM_H = 1.31                       # m, walk median camera height (Global Constraints)
ALPHA_VIEW_MIN = 0.9               # median twin alpha in the column box
NEAR_MARGIN_M = 0.3                # a pixel nearer than the column minus this is an occluder
NEAR_SHARE_MAX = 0.20              # at most this share of the box pixels may be occluders
ALPHA_BEAM_MIN = 0.5               # reliable twin depth
BAND_DEG = 10.0                    # twin scan band about the horizon
FACE_W = 180                       # px per 90-degree face (2 px per degree)
REF_SPACING_M = 1.0                # walk poses for the reference map
DISC_M = 1.5                       # walk outline discs (robot_tours.DISC)
JPEG_Q = 95
LOS_BAND_M = 0.2                   # R9: formwork 0.1 m (PAD_M of the placement) plus one 0.1 m cell
PRUNE_M = 0.25                     # R10: = dr_env.REACH_M, a policy stops within this of its target
NEAR_FOOT_M = 0.3                  # reference diagnostics: twin hit cells this close to a BIM footprint
HIT_MIN = 2                        # R11: an occupied cell has at least this many beams ending in it (and h >= m)
CORRIDOR_M = 0.30                  # R11: cells this close to the walk polyline are free
WALK_GAP_M = 2.0                   # R11: walk poses further apart than this are not joined (registration gaps)
KEY_DEC = 3                        # pose cache keys rounded to 1 mm
POSE_TOL = 1e-6                    # m, "the drone's pose" in TwinWorld
TIE_TOL = 1e-9                     # lockin_progress R4
CLASSES = ("dokulmus", "kalipta", "filiz")
POLICIES = ("greedy", "hybrid", "e2e", "e2e_shaped", "e2e_mask", "hybrid_res", "e2e_bc", "e2e_dagger", "e2e_il",
            "e2e_mask_long", "e2e_mask_ms")
SEEDS = (0, 1, 2)
TWIN_PLY = os.path.join(REPO, "work", "out", "samedata", "lockin", "twins", CLIP, "run", "export_30000.ply")
DRONE = os.path.join(REPO, "work", "out", "samedata", "drone")
OUT = os.path.join(DRONE, "twin")
REF_NAME = "reference_counts"      # R11; drone/twin/reference/ holds the first (sticky-rule) reference
REF_DIR = os.path.join(OUT, REF_NAME)
REF_FORMAT = "drone-twin-reference/2"
MODELS = os.path.join(DRONE, "models")
TEST_S2 = os.path.join(REPO, "work", "out", "samedata", "realtest", "bim_s2")
LOC = os.path.join(REPO, "work", "out", "samedata", "realtest", "loc")


# ------------------------------------------------------------------------------------------------ frame
@dataclass
class TwinFrame:
    """Plan frame (metres, z above the floor) <-> twin frame (the COLMAP frame of loc/sfm/<clip>, sfm units)."""

    W: np.ndarray          # (3, 3) rows x, y, up of the gravity frame, in twin coordinates
    z_floor: float         # floor height in the gravity frame (sfm units)
    s: float               # plan metres per sfm unit
    theta: float           # plan rotation (radians)
    t: np.ndarray          # (2,) plan shift (m)

    def _r2(self) -> np.ndarray:
        c, n = math.cos(self.theta), math.sin(self.theta)
        return np.array([[c, -n], [n, c]])

    def plan_rotation(self) -> np.ndarray:
        """Rotation taking a twin direction to the plan direction (lengths x s give metres)."""
        R3 = np.eye(3)
        R3[:2, :2] = self._r2()
        return R3 @ np.asarray(self.W, float)

    def plan_points_to_twin(self, P) -> np.ndarray:
        """(N, 3) plan x, y (m) and height above the floor (m) -> (N, 3) twin points."""
        P = np.atleast_2d(np.asarray(P, float))
        pxy = (P[:, :2] - np.asarray(self.t, float)) @ self._r2() / self.s
        pz = self.z_floor + P[:, 2] / self.s
        return np.c_[pxy, pz] @ np.asarray(self.W, float)

    def twin_points_to_plan(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        p = X @ np.asarray(self.W, float).T
        xy = self.s * p[:, :2] @ self._r2().T + np.asarray(self.t, float)
        return np.c_[xy, self.s * (p[:, 2] - self.z_floor)]

    def height_of(self, X) -> float:
        """Height above the floor (m) of one twin point."""
        return float(self.s * ((np.asarray(self.W, float) @ np.asarray(X, float))[2] - self.z_floor))

    def plan_to_twin(self, x: float, y: float, h: float, yaw: float, pitch: float = 0.0,
                     roll: float = 0.0) -> tuple:
        """Camera at plan (x, y), h above the floor, looking along yaw (counter-clockwise from +x; +pitch = nose
        down) -> world-to-camera (R_wc, t_wc) of the twin (x_cam = R_wc @ X + t_wc, gs_render's convention)."""
        C = self.plan_points_to_twin([[x, y, h]])[0]
        c, n = math.cos(self.theta), math.sin(self.theta)
        Rz = np.array([[c, -n, 0.0], [n, c, 0.0], [0.0, 0.0, 1.0]])
        R_wc = CR.cam_matrix(yaw, pitch, roll) @ Rz @ np.asarray(self.W, float)
        return R_wc, -R_wc @ C


def load_registration(clip: str = CLIP, plan: str = PLAN, tag: str = TAG) -> tuple:
    import realtest_loc as RL
    reg = json.load(open(RL.reg_path(clip, plan, tag), encoding="utf-8"))
    sfm = json.load(open(os.path.join(LOC, "sfm", clip, "sfm.json"), encoding="utf-8"))
    return reg, sfm


def frame_from_registration(reg: dict, sfm: dict) -> TwinFrame:
    import register_sfm as RS
    poses = sorted(sfm["poses"], key=lambda p: p["name"])
    g, _ = RS.gravity_from_cameras([np.array(p["R_cw"], float) for p in poses])
    Wm = RS.frame_from_gravity(g)
    C = np.array([p["center"] for p in poses], float)
    s = float(reg["scale"])
    z_floor = float(np.median((C @ Wm.T)[:, 2])) - float(reg["cam_h_m"]) / s
    return TwinFrame(W=Wm, z_floor=z_floor, s=s, theta=math.radians(float(reg["theta_deg"])),
                     t=np.array(reg["shift"], float))


def twin_camera(cam) -> CR.Camera:
    """The twin's pinhole camera: fx, fy, cx, cy and size of the walk camera, no distortion (R2)."""
    return CR.Camera(cam.fx, cam.fy, cam.cx, cam.cy, width=cam.width, height=cam.height)


# ------------------------------------------------------------------------------------------------ view rules
def alpha_rule(alpha_box) -> tuple:
    """(counts, median alpha): the median twin alpha over the box pixels is at least ALPHA_VIEW_MIN."""
    a = np.asarray(alpha_box, float)
    if a.size == 0:
        return False, 0.0
    med = float(np.median(a))
    return bool(med >= ALPHA_VIEW_MIN), med


def occlusion_rule(depth_m_box, d_col: float) -> tuple:
    """(counts, nearer share): at most NEAR_SHARE_MAX of the box pixels are nearer than d_col - NEAR_MARGIN_M."""
    d = np.asarray(depth_m_box, float)
    if d.size == 0:
        return False, 1.0
    share = float(((d > 0) & (d < d_col - NEAR_MARGIN_M)).mean())
    return bool(share <= NEAR_SHARE_MAX), share


def _corners(column) -> np.ndarray:
    if isinstance(column, dict):
        column = column["corners"]
    return np.asarray(column, float)[:, :2]


def view_geometry(cam, column, xy, h: float = CAM_H, yaw: float | None = None, pitch: float = 0.0,
                  roll: float = 0.0) -> dict | None:
    """Silhouette edges, box, pixel box, P0 window, clipped window and column depth of a view; None when the column
    is behind the camera or its box misses the frame. yaw None: at the column centre."""
    K = _corners(column)
    ctr = K.mean(0)
    x, y = float(xy[0]), float(xy[1])
    if yaw is None:
        yaw = math.atan2(ctr[1] - y, ctr[0] - x)
    C = np.array([x, y, float(h)])
    Rm = CR.cam_matrix(yaw, pitch, roll)
    sp = CR.silhouette_points(K, ctr, C, Rm, cam)
    if sp is None:
        return None
    L, R = sp
    P = np.r_[L, R]
    box = [float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())]
    win = [int(v) for v in CR.window_of(L, R, cam.width, cam.height)]
    crop = [max(0, win[0]), max(0, win[1]), min(cam.width, win[2]), min(cam.height, win[3])]
    bx0, by0 = max(crop[0], math.floor(box[0])), max(crop[1], math.floor(box[1]))
    bx1, by1 = min(crop[2], math.ceil(box[2])), min(crop[3], math.ceil(box[3]))
    if bx1 <= bx0 or by1 <= by0:
        return None
    X = np.column_stack([np.repeat(K, len(CR.Z_LEVELS), 0), np.tile(CR.Z_LEVELS, len(K))])
    d_col = float(((X - C) @ Rm.T)[:, 2].min())
    return {"L": L, "R": R, "box": box, "box_px": [int(bx0), int(by0), int(bx1), int(by1)], "window": win,
            "crop_window": [int(v) for v in crop], "d_col": d_col, "yaw": float(yaw)}


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, float)


def _gs_render(scene, *args, **kw):
    import gs_render as G
    return G.render(scene, *args, **kw)


def jpeg_rgb(img, q: int = JPEG_Q) -> bytes:
    """Float RGB in [0, 1] -> JPEG bytes (uint8 rounding as gs_render.to_uint8; OpenCV wants BGR)."""
    import cv2
    a = np.clip(np.round(np.asarray(img, np.float64) * 255.0), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(a[..., ::-1]), [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def take_view(scene, frame: TwinFrame, cam, column, xy, *, h: float = CAM_H, yaw: float | None = None,
              pitch: float = 0.0, roll: float = 0.0, render_fn=None, diag: list | None = None) -> dict | None:
    """Render the twin view of a column from plan xy (camera h above the floor, pitch 0, yaw at the column unless
    given) and apply the alpha and occlusion rules (R3). Returns the view (box, windows, rule values and the JPEG q95
    bytes of the clipped window) or None when the view does not count; diag (a list) gets one entry per call."""
    x, y = float(xy[0]), float(xy[1])
    g = view_geometry(cam, column, (x, y), h, yaw, pitch, roll)
    note = {"xy": [x, y], "h": float(h)}
    if g is None:
        if diag is not None:
            diag.append({**note, "reason": "not_in_frame"})
        return None
    R_wc, t_wc = frame.plan_to_twin(x, y, h, g["yaw"], pitch, roll)
    a0, b0, a1, b1 = g["crop_window"]
    rf = render_fn or _gs_render
    out = rf(scene, R_wc, t_wc, cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height, window=[a0, b0, a1, b1],
             return_alpha=True, return_depth=True)
    alpha, depth = _np(out["alpha"]), _np(out["depth"])
    bx0, by0, bx1, by1 = g["box_px"]
    ab = alpha[by0 - b0:by1 - b0, bx0 - a0:bx1 - a0]
    db = depth[by0 - b0:by1 - b0, bx0 - a0:bx1 - a0] * frame.s
    ok_a, med = alpha_rule(ab)
    ok_o, share = occlusion_rule(db, g["d_col"])
    rec = {**note, "yaw": g["yaw"], "pitch": float(pitch), "roll": float(roll), "box": g["box"],
           "box_px": g["box_px"], "window": g["window"], "crop_window": g["crop_window"], "d_col": g["d_col"],
           "alpha_median": med, "near_share": share}
    reason = "alpha" if not ok_a else ("occluded" if not ok_o else "counted")
    if diag is not None:
        diag.append({**{k: v for k, v in rec.items() if k not in ("box_px",)}, "reason": reason})
    if reason != "counted":
        return None
    rec["jpeg"] = jpeg_rgb(_np(out["image"]))
    return rec


# ------------------------------------------------------------------------------------------------ twin scan
def face_camera() -> dict:
    """One 90-degree face of the twin scan (R4)."""
    f = FACE_W / 2.0
    half = int(math.ceil(f * math.tan(math.radians(BAND_DEG))))
    return {"fx": f, "fy": f, "cx": FACE_W / 2.0, "cy": float(half), "width": FACE_W, "height": 2 * half}


def render_faces(scene, frame: TwinFrame, xy, h: float = CAM_H, render_fn=None) -> list:
    fc = face_camera()
    rf = render_fn or _gs_render
    faces = []
    for k in range(4):
        yaw = k * math.pi / 2.0
        R_wc, t_wc = frame.plan_to_twin(float(xy[0]), float(xy[1]), h, yaw)
        o = rf(scene, R_wc, t_wc, fc["fx"], fc["fy"], fc["cx"], fc["cy"], fc["width"], fc["height"],
               return_alpha=True, return_depth=True)
        faces.append({"yaw": yaw, "alpha": _np(o["alpha"]), "depth": _np(o["depth"])})
    return faces


def beams_from_faces(faces: list, s: float, n_beams: int = W.N_BEAMS, max_range: float = W.MAX_RANGE,
                     alpha_min: float = ALPHA_BEAM_MIN) -> tuple:
    """Ranges (m) and reliability of n_beams beams (beam k at k * 360 / n deg, counter-clockwise from +x) from the
    four faces' alpha and depth (twin units) (R4)."""
    fc = face_camera()
    xn = (np.arange(fc["width"]) + 0.5 - fc["cx"]) / fc["fx"]
    stretch = np.sqrt(1.0 + xn * xn)
    az, rmin, acol = [], [], []
    for f in faces:
        A = np.asarray(f["alpha"], float)
        D = np.asarray(f["depth"], float) * s
        ok = (A >= alpha_min) & (D > 0)
        Hr = np.where(ok, D * stretch[None, :], np.inf)
        az.append(f["yaw"] - np.arctan(xn))
        rmin.append(Hr.min(0))
        acol.append(A.T)
    az, rmin, acol = np.concatenate(az), np.concatenate(rmin), np.concatenate(acol, 0)
    beams = W.beam_angles(n_beams)
    member = np.abs(W.robot.wrap(az[None, :] - beams[:, None])) <= math.pi / int(n_beams) + 1e-12
    ranges = np.minimum(np.where(member, rmin[None, :], np.inf).min(1), float(max_range))
    reliable = np.zeros(len(beams), bool)
    for b in range(len(beams)):
        px = acol[member[b]]
        reliable[b] = px.size > 0 and float(np.median(px)) >= alpha_min
    return ranges, reliable


def twin_scan(scene, frame: TwinFrame, xy, h: float = CAM_H, n_beams: int = W.N_BEAMS,
              max_range: float = W.MAX_RANGE, render_fn=None) -> tuple:
    """Range scan from the twin's rendered depth at plan xy, h above the floor: (ranges (n,), reliable (n,))."""
    return beams_from_faces(render_faces(scene, frame, xy, h, render_fn), frame.s, n_beams, max_range)


def masked_ranges(ranges, reliable) -> np.ndarray:
    """Ranges with NaN on unreliable beams (dr_world.OnlineMap.update skips NaN beams)."""
    return np.where(np.asarray(reliable, bool), np.asarray(ranges, float), np.nan)


# ------------------------------------------------------------------------------------------------ storey and maps
def walk_poses(xy, spacing: float = REF_SPACING_M) -> np.ndarray:
    """Poses in the given (time) order; one is kept when it is `spacing` from the last kept one (R5)."""
    P = np.asarray(xy, float)
    if len(P) == 0:
        return P.reshape(0, 2)
    keep = [P[0]]
    for p in P[1:]:
        if math.hypot(*(p - keep[-1])) >= spacing:
            keep.append(p)
    return np.array(keep)


def template_of(st) -> object:
    """The twin storey's grid: outline, BIM columns and walls occupied (robot.OccupancyGrid, 0.10 m)."""
    return W.grid_of(list(st.columns) + list(st.obstacles), st.outline)


def count_scan(template, h, m, xy, ranges, max_range: float = W.MAX_RANGE) -> None:
    """Add one scan taken at xy to the counts in place (R11): h += 1 in the cell where a beam ends, m += 1 in every
    cell it passes through. Traversal and hit rule of dr_world.OnlineMap.update (beam k at k * 360 / n degrees; a
    max-range beam ends nowhere; NaN beams count nothing)."""
    mr = float(max_range)
    rng = np.clip(np.asarray(ranges, float), 0.0, mr)
    ang = W.beam_angles(len(rng))
    hitb = rng < mr - W.TOL
    limit = np.where(hitb, rng + W.TOL, rng)
    alive = np.ones(len(ang), bool)
    hr, hc, pr, pc = [], [], [], []
    for idx, r, c, t_in, t_out in W._walk(template, np.asarray(xy, float)[:2], ang, limit, alive):
        inb = W._in_grid(template, r, c)
        if not inb.all():
            alive[idx[~inb]] = False
            idx, r, c, t_in, t_out = idx[inb], r[inb], c[inb], t_in[inb], t_out[inb]
        crossed = t_out - t_in >= W.ZERO_LEN
        is_hit = hitb[idx] & crossed & (t_out > rng[idx] + W.HIT_TOL)
        if is_hit.any():
            hr.append(r[is_hit])
            hc.append(c[is_hit])
            alive[idx[is_hit]] = False
        passed = crossed & ~is_hit
        pr.append(r[passed])
        pc.append(c[passed])
    if hr:
        np.add.at(h, (np.concatenate(hr), np.concatenate(hc)), 1)
    if pr:
        np.add.at(m, (np.concatenate(pr), np.concatenate(pc)), 1)


def scan_counts(template, poses, scans, max_range: float = W.MAX_RANGE) -> tuple:
    """(h, m) int32 arrays on the template's grid over (ranges, reliable) scans at poses, reliable beams only (R11)."""
    h = np.zeros(tuple(template.shape), np.int32)
    m = np.zeros(tuple(template.shape), np.int32)
    for xy, (rng, rel) in zip(poses, scans):
        count_scan(template, h, m, xy, masked_ranges(rng, rel), max_range)
    return h, m


def count_state(h, m, prior_occ=None, free_prior=None) -> np.ndarray:
    """State (UNKNOWN, FREE, OCC) from the counts (R11): occupied when h >= HIT_MIN and h >= m, free when m >= 1 and
    not occupied, unknown otherwise; free_prior cells (the walk corridor) are free and prior_occ cells occupied, the
    prior winning."""
    h, m = np.asarray(h), np.asarray(m)
    occ = (h >= HIT_MIN) & (h >= m)
    free = (m >= 1) & ~occ
    if free_prior is not None:
        fp = np.asarray(free_prior, bool)
        occ &= ~fp
        free |= fp
    if prior_occ is not None:
        po = np.asarray(prior_occ, bool)
        occ |= po
        free &= ~po
    state = np.full(h.shape, W.UNKNOWN, np.uint8)
    state[free] = W.FREE
    state[occ] = W.OCC
    return state


def walk_corridor(template, walk, radius: float = CORRIDOR_M, gap: float = WALK_GAP_M) -> np.ndarray:
    """Cells whose centre lies within radius of the walk polyline (R11): segments join consecutive walk poses (time
    order) at most gap apart; a pose without such a neighbour gives a disc."""
    P = np.asarray(walk, float).reshape(-1, 2)
    out = np.zeros(tuple(template.shape), bool)
    if len(P) == 0:
        return out
    joined = np.hypot(*np.diff(P, axis=0).T) <= gap if len(P) > 1 else np.zeros(0, bool)
    segs = [(P[i], P[i + 1]) for i in np.flatnonzero(joined)]
    lone = np.ones(len(P), bool)
    lone[:-1] &= ~joined
    lone[1:] &= ~joined
    segs += [(P[i], P[i]) for i in np.flatnonzero(lone)]
    res, org = float(template.res), np.asarray(template.origin, float)
    rows, cols = int(template.shape[0]), int(template.shape[1])
    for a, b in segs:
        lo, hi = np.minimum(a, b) - radius - res, np.maximum(a, b) + radius + res
        c0, r0 = (max(0, int(v)) for v in np.floor((lo - org) / res))
        c1, r1 = int(np.floor((hi[0] - org[0]) / res)) + 1, int(np.floor((hi[1] - org[1]) / res)) + 1
        c1, r1 = min(cols, c1), min(rows, r1)
        if c0 >= c1 or r0 >= r1:
            continue
        X, Y = np.meshgrid(org[0] + (np.arange(c0, c1) + 0.5) * res, org[1] + (np.arange(r0, r1) + 0.5) * res)
        d = b - a
        L2 = float(d @ d)
        t = np.zeros_like(X) if L2 == 0.0 else np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / L2, 0.0, 1.0)
        dist = np.hypot(X - (a[0] + t * d[0]), Y - (a[1] + t * d[1]))
        out[r0:r1, c0:c1] |= dist <= radius + 1e-9
    return out


def reference_from_counts(template, prior_occ, h, m, free_prior=None) -> tuple:
    """(OccupancyGrid occupied wherever the state is not free, state) from the counts (R11, R5)."""
    state = count_state(h, m, prior_occ, free_prior)
    return W.grid_from_mask(template, state != W.FREE), state


def reference_from_scans(template, prior_occ, poses, scans, walk=None) -> tuple:
    """Collision reference from twin scans (R5, R11): (OccupancyGrid where only free cells are free, state). walk:
    the walk poses whose corridor is free (None: no corridor)."""
    h, m = scan_counts(template, poses, scans)
    fp = None if walk is None else walk_corridor(template, walk)
    return reference_from_counts(template, prior_occ, h, m, fp)


def reference_map(scene, frame: TwinFrame, storey, walk, h: float = CAM_H, render_fn=None):
    """The reference map of the plan: twin scans at the walk poses (every 1.0 m) and their corridor, see R5, R11."""
    tmpl = template_of(storey)
    scans = [twin_scan(scene, frame, p, h, render_fn=render_fn) for p in walk]
    return reference_from_scans(tmpl, tmpl.occ, walk, scans, walk=walk)[0]


class CountingMap(W.OnlineMap):
    """dr_world.OnlineMap under the counting rule (R11): h and m over the scans given to update, state by count_state
    with the prior (no walk corridor). A cell can go back from occupied to free; the grid cache is dropped whenever
    the occupied mask changes. Used for the Episodes' online map on the reference inside TwinWorld."""

    def __init__(self, template, prior_occ=None, max_range: float = W.MAX_RANGE):
        super().__init__(template, prior_occ=prior_occ, max_range=max_range)
        self.h = np.zeros(self.state.shape, np.int32)
        self.m = np.zeros(self.state.shape, np.int32)

    def update(self, xy, ranges, max_range: float | None = None) -> int:
        mr = self.max_range if max_range is None else float(max_range)
        count_scan(self.template, self.h, self.m, xy, ranges, mr)
        new = count_state(self.h, self.m, self.prior)
        if ((new == W.OCC) != (self.state == W.OCC)).any():
            self._grid = None
        changed = int((new != self.state).sum())
        self.state[...] = new
        return changed


def formwork_band(corners, band: float = LOS_BAND_M) -> np.ndarray:
    """A column footprint dilated by `band` m with mitred corners (R9): a rectangle stays a rectangle with the same
    centre, each side band m further out."""
    import shapely
    P = shapely.Polygon(np.asarray(corners, float)[:, :2]).buffer(float(band), join_style="mitre")
    return np.asarray(P.exterior.coords, float)[:-1]


def bim_columns_of(storey) -> dict:
    """{column id: BIM corners (N, 2)}: storey.meta['bim_columns'] when the storey's columns are formwork bands (R9),
    else the storey's columns."""
    bim = storey.meta.get("bim_columns") if isinstance(storey.meta, dict) else None
    polys = storey.columns if bim is None else bim
    return {str(c): np.asarray(p, float)[:, :2] for c, p in zip(storey.column_ids, polys)}


def twin_storey(reg: dict, els: list, clip: str = CLIP, plan: str = PLAN, tag: str = TAG,
                band: float = LOS_BAND_M) -> tuple:
    """(Storey, walk poses) of the twin test (R6). The storey's columns are the BIM footprints dilated by `band` (R9);
    the BIM corners stay in meta['bim_columns'] for take_view. The start is the first walk pose; choose_start snaps
    it."""
    import realtest_loc as RL
    import shapely
    from shapely.ops import unary_union
    traj = sorted(reg["trajectory"], key=lambda q: RL.tsec(q["name"]))
    P = np.array([[float(q["x"]), float(q["y"])] for q in traj])
    U = unary_union([shapely.Point(p).buffer(DISC_M, 8) for p in P])
    G = max(U.geoms, key=lambda g: g.area) if hasattr(U, "geoms") else U
    outline = np.asarray(G.exterior.coords, float)[:-1]
    poly = shapely.Polygon(outline)
    inside = shapely.contains(poly, shapely.points(P))
    walk = walk_poses(P[inside])
    cols = [e for e in els if e["class"] == "IfcColumn"]
    walls = [e for e in els if e["class"] == "IfcWallStandardCase"]
    bim = [np.asarray(e["corners"], float)[:, :2] for e in cols]
    st = W.Storey(outline=outline, columns=[formwork_band(K, band) for K in bim],
                  column_ids=[str(e["guid"]) for e in cols], obstacles=[np.asarray(e["corners"], float) for e in walls],
                  start=walk[0].copy(), level="twin", seed=0,
                  meta={"source": "twin", "clip": clip, "plan": plan, "tag": tag, "walk_poses": int(len(walk)),
                        "frames": int(len(P)), "frames_inside": int(inside.sum()), "los_band_m": float(band),
                        "bim_columns": bim})
    return st, walk


def choose_start(reference, walk, max_m: float = W.SNAP_M) -> tuple:
    """(start xy, walk index) of the first walk pose that snaps within max_m to a plan-free reference cell in the
    largest connected plan-free region; (None, None) when no pose does (R6)."""
    lab, sizes = W._components(reference)
    if len(sizes) == 0:
        return None, None
    _G, node = reference.free_graph()
    big = int(np.argmax(sizes))
    for k, p in enumerate(np.asarray(walk, float)):
        q = W.snap_free(reference, p, max_m)
        if q is None:
            continue
        r, c = reference.world_to_cell(q)
        if reference.in_bounds((r, c)) and node[r, c] >= 0 and lab[node[r, c]] == big:
            return np.asarray(q, float), k
    return None, None


def candidate_check(reference, storey) -> dict:
    """Candidate viewpoints per column on the reference (dr_env.view_candidates; storey.start must snap). ok is False
    when most columns (more than half) have none: cmd_run stops then (R9)."""
    import dr_env as E
    c = E.view_candidates(reference, storey)
    counts = {str(cid): int(len(c[cid]["xy"])) for cid in storey.column_ids}
    k = int(sum(v == 0 for v in counts.values()))
    return {"counts": counts, "total": len(counts), "no_candidate": k, "ok": bool(2 * k <= len(counts))}


def twin_hits(template, poses, scans) -> np.ndarray:
    """Cells where a reliable twin beam ended (an online map without prior over the same scans: state OCC)."""
    om = W.OnlineMap(template)
    for xy, (rng, rel) in zip(poses, scans):
        om.update(np.asarray(xy, float), masked_ranges(rng, rel))
    return om.state == W.OCC


def hits_near_columns(template, hits, storey, near_m: float = NEAR_FOOT_M) -> dict:
    """{column id: number of hit cells whose centre is within near_m of the column's BIM footprint (inside too)}."""
    import shapely
    rc = np.argwhere(np.asarray(hits, bool))
    xy = np.asarray(template.origin, float)[None, :] + (rc[:, ::-1] + 0.5) * float(template.res)
    pts = shapely.points(xy) if len(xy) else None
    out = {}
    for cid, K in bim_columns_of(storey).items():
        if pts is None:
            out[cid] = 0
            continue
        lo, hi = K.min(0) - near_m - template.res, K.max(0) + near_m + template.res
        m = (xy[:, 0] >= lo[0]) & (xy[:, 0] <= hi[0]) & (xy[:, 1] >= lo[1]) & (xy[:, 1] <= hi[1])
        out[cid] = int((shapely.distance(shapely.Polygon(K), pts[m]) <= near_m + 1e-9).sum()) if m.any() else 0
    return out


# ------------------------------------------------------------------------------------------------ episode adapter
class TwinWorld:
    """Runs the Task 2-3 episode code unchanged on the twin (R7). scan_fn(xy, n_beams, max_range) -> (ranges,
    reliable); view_fn(column_id, bim_corners, xy) -> view dict or None (take_view in the runs; the BIM corners of
    bim_columns_of, R9). A pose the twin refuses is dropped from the open Episodes' candidates (R10). An online map
    made on the reference while the context is open is a CountingMap (R11)."""

    MODULES = ("dr_world", "dr_env", "dr_policies", "dr_train")

    def __init__(self, storey, reference, scan_fn, view_fn, extra_modules=()):
        self.storey, self.reference = storey, reference
        self.scan_fn, self.view_fn = scan_fn, view_fn
        self.extra = list(extra_modules)
        self.cid = {self._poly_key(p): c for p, c in zip(storey.columns, storey.column_ids)}
        self.bim = bim_columns_of(storey)
        self.scan_cache, self.view_cache = {}, {}
        self.refused = {}                                   # column id -> poses the twin refused, in order
        self.episodes = []                                  # dr_env.Episode objects created inside the context
        self.last_xy = None
        self.calls = {"scan": 0, "scan_rendered": 0, "valid_view": 0, "gated": 0, "gated_cached": 0,
                      "gate_refused": 0, "candidates_pruned": 0, "counting_maps": 0}
        self._orig = {"scan": W.scan, "valid_view": W.valid_view, "OnlineMap": W.OnlineMap}
        self._patched = []
        self._saved = {}
        self._cache_before = None

    @staticmethod
    def _poly_key(poly) -> bytes:
        return np.ascontiguousarray(np.round(np.asarray(poly, float)[:, :2], 9)).tobytes()

    @staticmethod
    def pose_key(xy) -> tuple:
        return round(float(xy[0]), KEY_DEC), round(float(xy[1]), KEY_DEC)

    def scan(self, true, xy, n_beams: int = W.N_BEAMS, max_range: float = W.MAX_RANGE) -> np.ndarray:
        if true is not self.reference:
            return self._orig["scan"](true, xy, n_beams, max_range)
        key = (self.pose_key(xy), int(n_beams), float(max_range))
        if key not in self.scan_cache:
            self.scan_cache[key] = self.scan_fn(np.asarray(xy, float)[:2], int(n_beams), float(max_range))
            self.calls["scan_rendered"] += 1
        self.calls["scan"] += 1
        self.last_xy = np.asarray(xy, float)[:2].copy()
        rng, rel = self.scan_cache[key]
        return masked_ranges(rng, rel)

    def online_map(self, template, prior_occ=None, max_range: float = W.MAX_RANGE):
        """R11: dr_world.OnlineMap while the context is open; a CountingMap on the reference, the plan's map else."""
        if template is not self.reference:
            return self._orig["OnlineMap"](template, prior_occ=prior_occ, max_range=max_range)
        self.calls["counting_maps"] += 1
        return CountingMap(template, prior_occ=prior_occ, max_range=max_range)

    def valid_view(self, true, p, column_poly, earlier) -> bool:
        ok = self._orig["valid_view"](true, p, column_poly, earlier)
        if true is not self.reference:
            return ok
        self.calls["valid_view"] += 1
        p2 = np.asarray(p, float)[:2]
        if not ok or self.last_xy is None or math.hypot(*(p2 - self.last_xy)) > POSE_TOL:
            return ok
        cid = self.cid.get(self._poly_key(column_poly))
        if cid is None:
            raise KeyError("valid_view: the column polygon is not one of the twin storey's columns")
        key = (cid, self.pose_key(p2))
        if key in self.view_cache:
            self.calls["gated_cached"] += 1
        else:
            self.view_cache[key] = self.view_fn(cid, self.bim[cid], p2)
            self.calls["gated"] += 1
        if self.view_cache[key] is None:
            self._refuse(cid, p2)
            return False
        return True

    def _refuse(self, cid: str, p2: np.ndarray) -> None:
        """R10: drop the column's candidates within PRUNE_M of a refused pose from every open Episode on the
        reference (ep.cands is dr_env's cached view_candidates object, so later lookups see it too), then recompute
        ep.open[cid] as the Episode does (Episode._further)."""
        self.calls["gate_refused"] += 1
        self.refused.setdefault(cid, []).append(p2.copy())
        done = set()
        for ep in self.episodes:
            if getattr(ep, "true", None) is not self.reference or not hasattr(ep, "open"):
                continue
            c = ep.cands.get(cid)
            if c is not None and id(c) not in done:
                done.add(id(c))
                self._prune(c, p2)
            ep.open[cid] = bool(ep._further(cid))

    def _prune(self, c: dict, p2: np.ndarray) -> None:
        xy = np.asarray(c["xy"], float).reshape(-1, 2)
        if len(xy) == 0:
            return
        keep = np.hypot(xy[:, 0] - p2[0], xy[:, 1] - p2[1]) > PRUNE_M + 1e-9
        if keep.all():
            return
        if id(c) not in self._saved:
            self._saved[id(c)] = (c, {k: c[k] for k in ("xy", "rc", "bearing")})
        for k in ("xy", "rc", "bearing"):
            c[k] = c[k][keep]
        self.calls["candidates_pruned"] += int((~keep).sum())

    def gated_views(self) -> list:
        """(column id, pose key) of every gated view that passed the twin rules, in gate order."""
        return [k for k, v in self.view_cache.items() if v is not None]

    def __enter__(self):
        import functools
        import dr_env as E
        self._cache_before = self.storey._grid_cache
        self.storey._grid_cache = (W._geom_key(self.storey), self.reference)
        repl = {"scan": self.scan, "valid_view": self.valid_view, "OnlineMap": self.online_map}
        mods = [sys.modules[m] for m in self.MODULES if m in sys.modules] + self.extra
        for m in mods:
            for name, orig in self._orig.items():
                if getattr(m, name, None) is orig:
                    setattr(m, name, repl[name])
                    self._patched.append((m, name, orig))
        init0 = E.Episode.__init__

        @functools.wraps(init0)
        def init(ep, *a, **kw):                             # registered first: the start pose is gated in __init__
            self.episodes.append(ep)
            init0(ep, *a, **kw)
        E.Episode.__init__ = init
        self._patched.append((E.Episode, "__init__", init0))
        return self

    def __exit__(self, *exc) -> bool:
        for m, name, orig in reversed(self._patched):
            setattr(m, name, orig)
        self._patched = []
        for c, arrays in self._saved.values():              # dr_env's cached candidates as they were
            c.update(arrays)
        self._saved = {}
        self.episodes = []
        self.storey._grid_cache = self._cache_before
        return False


# ------------------------------------------------------------------------------------------------ run plumbing
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


def write_new(path: str, data: bytes) -> None:
    with open(path, "xb") as fh:
        fh.write(data)


def json_bytes(obj) -> bytes:
    return (json.dumps(_jsonable(obj), indent=1) + "\n").encode("utf-8")


def views_of_result(res: dict, storey) -> list | None:
    """[(column id, (x, y))] from a run result: 'views' as {column id: [xy, ...]} (Episode.views) or as a list of
    {'column', 'xy'}; None when the result carries no views."""
    v = res.get("views", res.get("view_poses"))
    if v is None:
        return None
    out = []
    try:
        if isinstance(v, dict):
            order = {c: i for i, c in enumerate(storey.column_ids)}
            for c in sorted(v, key=lambda c: order.get(c, len(order))):
                out += [(str(c), (float(p[0]), float(p[1]))) for p in v[c]]
        else:
            out = [(str(e["column"]), (float(e["xy"][0]), float(e["xy"][1]))) for e in v]
    except (KeyError, TypeError, IndexError, ValueError):
        return None                                         # unknown format: the gate's record is used instead
    if any(c not in storey.column_ids for c, _ in out):
        return None
    return out


def run_twin(storey, reference, frame: TwinFrame, cam, scene, runner, out_dir: str, *, render_fn=None,
             header: dict | None = None) -> dict:
    """One navigation episode on the twin through runner(storey) (a Task 3 run_* function), then the crops of its
    counted views and run.json under out_dir (created here; it must not exist)."""
    if os.path.exists(out_dir):
        raise FileExistsError(out_dir)
    t0 = time.time()
    attempts = []

    def scan_fn(xy, n_beams, max_range):
        return twin_scan(scene, frame, xy, CAM_H, n_beams, max_range, render_fn=render_fn)

    def view_fn(cid, poly, xy):
        d = []
        rec = take_view(scene, frame, cam, poly, xy, render_fn=render_fn, diag=d)
        attempts.append({"column": cid, "stage": "episode", **d[-1]})
        return rec

    with TwinWorld(storey, reference, scan_fn, view_fn) as world:
        res = dict(runner(storey))
    if world.calls["scan"] == 0 or world.calls["valid_view"] == 0:
        raise RuntimeError(f"the episode bypassed the twin (calls {world.calls}): Task 2-3 code does not route "
                           "through dr_world.scan / valid_view on the storey's true grid")
    listed = views_of_result(res, storey)
    views = listed if listed is not None else [(c, k) for c, k in world.gated_views()]
    polys = bim_columns_of(storey)                          # box, window and d_col from the BIM corners (R9)
    os.makedirs(os.path.join(out_dir, "crops"))
    rows, counted = [], {c: 0 for c in storey.column_ids}
    for cid, xy in views:
        key = (cid, world.pose_key(xy))
        gated = key in world.view_cache
        if gated:
            rec = world.view_cache[key]
        else:
            d = []
            rec = take_view(scene, frame, cam, polys[cid], xy, render_fn=render_fn, diag=d)
            attempts.append({"column": cid, "stage": "post_check", **d[-1]})
        row = {"column": cid, "xy": [float(xy[0]), float(xy[1])], "gated_in_episode": gated, "counted": rec is not None}
        if rec is not None:
            code = f"V{sum(r['counted'] for r in rows) + 1:04d}"
            path = os.path.join(out_dir, "crops", code + ".jpg")
            write_new(path, rec["jpeg"])
            row.update(code=code, crop=path.replace("\\", "/"),
                       **{k: v for k, v in rec.items() if k not in ("jpeg", "xy")})
            counted[cid] += 1
        rows.append(row)
    n_view = [counted[c] for c in storey.column_ids]
    reasons = {}
    for a in attempts:
        reasons[a["reason"]] = reasons.get(a["reason"], 0) + 1
    twin = {"columns_total": len(storey.column_ids), "columns_viewed": int(sum(v > 0 for v in n_view)),
            "views_counted": int(sum(n_view)), "views_listed": len(views),
            "views_per_column_mean": float(np.mean(n_view)) if n_view else 0.0,
            "views_rejected_post_check": int(sum(not r["counted"] for r in rows)),
            "view_attempts": len(attempts), "attempt_reasons": reasons, "calls": dict(world.calls),
            "views_from": "result" if listed is not None else "gate",
            "refused_poses": {c: [[float(v) for v in p] for p in ps] for c, ps in world.refused.items()}}
    metrics = {k: v for k, v in res.items() if k not in ("views", "view_poses", "path")}
    doc = {"format": "drone-twin-run/1", **(header or {}), "storey": {
        "columns": len(storey.column_ids), "column_ids": list(storey.column_ids), "start": storey.start,
        "meta": storey.meta}, "metrics": metrics, "twin": twin, "views": rows, "attempts": attempts,
        "path": res.get("path"), "seconds": round(time.time() - t0, 1)}
    write_new(os.path.join(out_dir, "run.json"), json_bytes(doc))
    return doc


# ------------------------------------------------------------------------------------------------ labels
def _top(m: np.ndarray):
    top = np.flatnonzero(np.abs(m - m.max()) <= TIE_TOL)
    return CLASSES[int(top[0])] if len(top) == 1 else None


def fuse_labels(views: list, probs_by_seed: dict, truth: dict, columns=None) -> dict:
    """views: [{code, column}] in view order; probs_by_seed: {seed: {code: [p per CLASSES]}}; truth: {column: class}
    for the storey's columns. Per-column fused and single-view labels and accuracy counts (R8)."""
    seeds = sorted(probs_by_seed)
    mean, missing = {}, 0
    for v in views:
        P = [probs_by_seed[s].get(v["code"]) for s in seeds]
        if not seeds or any(p is None or not np.any(np.asarray(p, float) > 0) for p in P):
            missing += 1
            continue
        mean[v["code"]] = np.mean([np.asarray(p, float) for p in P], axis=0)
    by_col = {}
    for v in views:
        if v["code"] in mean:
            by_col.setdefault(v["column"], []).append(v["code"])
    cols = list(columns) if columns is not None else sorted(set(truth) | set(by_col))
    out, s = {}, {"columns": len(cols), "columns_with_truth": 0, "viewed": 0, "viewed_with_truth": 0,
                  "fused_correct": 0, "single_correct": 0, "views_with_truth": 0, "view_correct": 0,
                  "views_missing": missing}
    for c in cols:
        codes = by_col.get(c, [])
        tr = truth.get(c)
        fused = _top(np.mean([mean[k] for k in codes], axis=0)) if codes else None
        single = _top(mean[codes[0]]) if codes else None
        per_view = {k: _top(mean[k]) for k in codes}
        out[c] = {"truth": tr, "views": len(codes), "fused": fused, "single": single, "per_view": per_view,
                  "fused_probs": np.mean([mean[k] for k in codes], axis=0).round(5).tolist() if codes else None}
        s["viewed"] += bool(codes)
        if tr is None:
            continue
        s["columns_with_truth"] += 1
        s["viewed_with_truth"] += bool(codes)
        s["fused_correct"] += fused == tr
        s["single_correct"] += single == tr
        s["views_with_truth"] += len(codes)
        s["view_correct"] += sum(p == tr for p in per_view.values())
    n, nv = s["columns_with_truth"], s["viewed_with_truth"]
    s.update(fused_accuracy_of_truth=s["fused_correct"] / n if n else 0.0,
             single_accuracy_of_truth=s["single_correct"] / n if n else 0.0,
             fused_accuracy_of_viewed=s["fused_correct"] / nv if nv else 0.0,
             single_accuracy_of_viewed=s["single_correct"] / nv if nv else 0.0,
             view_accuracy=s["view_correct"] / s["views_with_truth"] if s["views_with_truth"] else 0.0)
    return {"columns": out, "summary": s}


# ------------------------------------------------------------------------------------------------ CLI
def sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def gpu_guard(device: str) -> dict:
    """vlm_baseline.gpu_check before any GPU job; stops when another job holds the GPU."""
    if not str(device).startswith("cuda"):
        return {"skipped": True, "device": device}
    import vlm_baseline as VB
    chk = VB.gpu_check()
    if not chk["ok"]:
        raise SystemExit(f"GPU check failed: {chk.get('error') or chk.get('blocking')}")
    return chk


def load_twin(device: str):
    import gs_render as G
    return G.to_device(G.load_ply(TWIN_PLY), device)


def log_line(text: str) -> None:
    import paths
    paths.log_line(text)


def load_context() -> dict:
    import realtest_loc as RL
    reg, cam_cv, els = RL.load_view(CLIP, PLAN, TAG)
    _, sfm = load_registration(CLIP, PLAN, TAG)
    frame = frame_from_registration(reg, sfm)
    storey, walk = twin_storey(reg, els)
    return {"reg": reg, "frame": frame, "cam": twin_camera(cam_cv), "els": els, "storey": storey, "walk": walk,
            "inputs": {"registration": sha16(RL.reg_path(CLIP, PLAN, TAG)),
                       "sfm_json": sha16(os.path.join(LOC, "sfm", CLIP, "sfm.json")),
                       "elements_json": sha16(os.path.join(LOC, "bim", "elements.json"))}}


def cmd_reference(device: str) -> None:
    out_json, out_npz = os.path.join(REF_DIR, "reference.json"), os.path.join(REF_DIR, "reference.npz")
    if os.path.exists(out_json) or os.path.exists(out_npz):
        raise SystemExit(f"{REF_DIR}: reference exists; outputs are never overwritten")
    gpu = gpu_guard(device)
    ctx = load_context()
    t0 = time.time()
    scene = load_twin(device)
    t_load = time.time() - t0
    scans = [twin_scan(scene, ctx["frame"], p, CAM_H) for p in ctx["walk"]]
    tmpl = template_of(ctx["storey"])
    hc, mc = scan_counts(tmpl, ctx["walk"], scans)                          # R11
    corridor = walk_corridor(tmpl, ctx["walk"])
    grid, state = reference_from_counts(tmpl, tmpl.occ, hc, mc, corridor)
    rel = np.array([s[1] for s in scans])
    inside = ~tmpl.occ
    wrc = tmpl.world_to_cell(np.asarray(ctx["walk"], float)).reshape(-1, 2)
    wrc = wrc[(wrc >= 0).all(1) & (wrc < np.array(tmpl.shape)).all(1)]
    # R9 diagnostics: candidate viewpoints per column on this reference and twin hits next to each BIM footprint
    storey = ctx["storey"]
    start, k_start = choose_start(grid, ctx["walk"])
    near = hits_near_columns(tmpl, hc > 0, storey)                         # = twin_hits (cells a reliable beam ended)
    chk = None
    if start is not None:
        storey.start = start
        chk = candidate_check(grid, storey)
    columns = {c: {"candidates": None if chk is None else chk["counts"][c], "hit_cells_near": near[c]}
               for c in storey.column_ids}
    os.makedirs(REF_DIR, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, occ=grid.occ, state=state, origin=grid.origin, shape=np.array(grid.shape),
                        res=np.array(grid.res), walk=ctx["walk"], ranges=np.array([s[0] for s in scans]),
                        reliable=rel, h=hc, m=mc)
    write_new(out_npz, buf.getvalue())
    wstate, wfree = state[wrc[:, 0], wrc[:, 1]], grid.plan_free[wrc[:, 0], wrc[:, 1]]
    counts = {"rule": "R11", "hit_min": HIT_MIN, "corridor_m": CORRIDOR_M, "walk_gap_m": WALK_GAP_M,
              "cells_corridor": int((corridor & inside).sum()),
              "cells_occupied_by_counts": int(((state == W.OCC) & inside).sum()),
              "cells_unknown": int(((state == W.UNKNOWN) & inside).sum()),
              "cells_hit_once_or_more": int(((hc > 0) & inside).sum()),
              "walk_pose_cells": int(len(wrc)), "walk_pose_cells_free": int((wstate == W.FREE).sum()),
              "walk_pose_cells_plan_free": int(wfree.sum()),
              "walk_pose_free_disc_median_m": float(np.median(grid.dist[wrc[:, 0], wrc[:, 1]])) if len(wrc) else None}
    doc = {"format": REF_FORMAT, "clip": CLIP, "plan": PLAN, "tag": TAG, "cam_h_m": CAM_H, **counts,
           "walk_poses": len(ctx["walk"]), "spacing_m": REF_SPACING_M, "twin_ply": TWIN_PLY.replace("\\", "/"),
           "twin_ply_sha16": sha16(TWIN_PLY), "inputs": ctx["inputs"], "npz_sha16": sha16(out_npz),
           "grid": {"origin": grid.origin, "shape": list(grid.shape), "res": grid.res},
           "cells_outline_free_bim": int(inside.sum()), "cells_free": int((state == W.FREE).sum()),
           "cells_free_share_of_outline": float((state == W.FREE)[inside].mean()),
           "cells_plan_free": int(grid.plan_free.sum()), "beams_reliable_share": float(rel.mean()),
           "los_band_m": storey.meta.get("los_band_m"), "near_foot_m": NEAR_FOOT_M, "start_walk_index": k_start,
           "columns_no_candidate": None if chk is None else chk["no_candidate"],
           "columns_with_hits_near": int(sum(v > 0 for v in near.values())), "columns": columns,
           "gpu_check": gpu, "device": device, "seconds_load": round(t_load, 1),
           "seconds_scans": round(time.time() - t0 - t_load, 1)}
    write_new(out_json, json_bytes(doc))
    log_line(f"dr_twin reference (R11 counts): {len(ctx['walk'])} walk poses, reliable beams {rel.mean():.3f}, free "
             f"share of the outline {doc['cells_free_share_of_outline']:.3f}, plan-free cells "
             f"{doc['cells_plan_free']}, columns without a candidate "
             f"{doc['columns_no_candidate']}/{len(storey.column_ids)} -> {REF_DIR}")
    print(json.dumps({k: v for k, v in _jsonable(doc).items() if k not in ("gpu_check", "columns")}))


def load_reference(storey) -> tuple:
    p = os.path.join(REF_DIR, "reference.npz")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}: run 'dr_twin.py reference' first")
    meta = json.load(open(os.path.join(REF_DIR, "reference.json"), encoding="utf-8"))
    if meta.get("format") != REF_FORMAT:
        raise SystemExit(f"{REF_DIR}: reference format {meta.get('format')!r}, run needs {REF_FORMAT!r} (R11)")
    z = np.load(p)
    tmpl = template_of(storey)
    if tuple(z["shape"]) != tuple(tmpl.shape) or not np.allclose(z["origin"], tmpl.origin):
        raise SystemExit("reference grid geometry differs from the twin storey's grid")
    return W.grid_from_mask(tmpl, z["occ"]), meta


def policy_runner(policy: str, seed: int | None):
    """runner(storey) of a Task 3 policy, and the model file (None for greedy)."""
    import dr_policies as P
    if policy == "greedy":
        return (lambda st: P.run_greedy(st)), None
    from stable_baselines3 import PPO
    path = os.path.join(MODELS, f"{policy}_seed{seed}.zip")
    if not os.path.exists(path):
        raise SystemExit(f"no model {path}")
    model = PPO.load(path, device="cpu")
    fn = P.runner(policy)
    return (lambda st: fn(st, model)), path


def cmd_run(policy: str, seed: int | None, name: str, device: str) -> None:
    if policy != "greedy" and seed is None:
        raise SystemExit(f"--policy {policy} needs --seed")
    out_dir = os.path.join(OUT, name)
    if os.path.exists(out_dir) or name in ("reference", REF_NAME):
        raise SystemExit(f"{out_dir} exists; outputs are never overwritten")
    gpu = gpu_guard(device)
    ctx = load_context()
    ref, refmeta = load_reference(ctx["storey"])
    start, k = choose_start(ref, ctx["walk"])
    if start is None:
        raise SystemExit("no walk pose snaps to a plan-free reference cell")
    ctx["storey"].start = start
    chk = candidate_check(ref, ctx["storey"])
    if not chk["ok"]:
        raise SystemExit(f"{chk['no_candidate']}/{chk['total']} columns have no candidate viewpoint on the reference "
                         "map: stop (R9, check the reference diagnostics)")
    runner, model_path = policy_runner(policy, seed if policy != "greedy" else None)
    scene = load_twin(device)
    header = {"policy": policy, "seed": seed if policy != "greedy" else None,
              "model": model_path and model_path.replace("\\", "/"),
              "model_sha16": model_path and sha16(model_path), "twin_ply_sha16": refmeta["twin_ply_sha16"],
              "reference_npz_sha16": refmeta["npz_sha16"], "inputs": ctx["inputs"], "start_walk_index": k,
              "cam_h_m": CAM_H, "los_band_m": ctx["storey"].meta.get("los_band_m"), "prune_m": PRUNE_M,
              "candidates": chk, "gpu_check": gpu, "device": device}
    doc = run_twin(ctx["storey"], ref, ctx["frame"], ctx["cam"], scene, runner, out_dir, header=header)
    t = doc["twin"]
    log_line(f"dr_twin run {name}: {policy} seed {header['seed']}, columns viewed {t['columns_viewed']}/"
             f"{t['columns_total']}, views {t['views_counted']}, refused {doc['metrics'].get('refused')} -> {out_dir}")
    print(json.dumps({"out": out_dir, "metrics": _jsonable(doc["metrics"]), "twin": _jsonable(t)}))


def cmd_label(name: str, device: str) -> None:
    d = os.path.join(OUT, name)
    out = os.path.join(d, "labels.json")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; outputs are never overwritten")
    run = json.load(open(os.path.join(d, "run.json"), encoding="utf-8"))
    gpu = gpu_guard(device)
    import arm5 as F
    import lockin_progress as LP
    import r2_qwen3vl as RQ
    import realtest_score3 as S
    import torch
    if tuple(F.CLASSES) != CLASSES or tuple(LP.CLASSES) != CLASSES:
        raise SystemExit(f"class order differs: model {F.CLASSES}, truth {LP.CLASSES}, here {CLASSES}")
    views = [{"code": v["code"], "column": v["column"], "path": v["crop"]} for v in run["views"] if v["counted"]]
    C, L = RQ.patch()
    proc = L.load_processor()
    ids = RQ.answer_ids(proc.tokenizer)
    probs, adapters = {}, {}
    t0 = time.time()
    for seed in SEEDS:
        adapter = os.path.join(RQ.arm_root(), "models", RQ.model_name(seed, ""))
        model, info = L.load_checked(adapter)
        probs[seed] = RQ._predict(model, proc, [{"code": v["code"], "path": v["path"]} for v in views], ids) \
            if views else {}
        adapters[seed] = {"adapter": adapter.replace("\\", "/"), "check": info}
        del model
        torch.cuda.empty_cache()
    head = json.load(open(os.path.join(TEST_S2, "rows.json"), encoding="utf-8"))
    truth_all, _, tinfo = LP.element_truth(head["rows"], S.labels_of(TEST_S2))
    cols = run["storey"]["column_ids"]
    truth = {c: truth_all[c] for c in cols if c in truth_all}
    fused = fuse_labels(views, probs, truth, columns=cols)
    doc = {"format": "drone-twin-labels/1", "run": name, "model": RQ.QWEN3_ID, "revision": RQ.QWEN3_REV,
           "seeds": list(SEEDS), "adapters": adapters, "classes": CLASSES, "gpu_check": gpu,
           "truth_source": "lockin_progress.element_truth on bim_s2 rows.json and the user's labels",
           "truth_info": {k: v for k, v in tinfo.items() if not k.endswith("_elements")},
           "probs_by_seed": probs, **fused, "seconds": round(time.time() - t0, 1)}
    write_new(out, json_bytes(doc))
    s = fused["summary"]
    log_line(f"dr_twin label {name}: fused {s['fused_correct']}/{s['columns_with_truth']}, single "
             f"{s['single_correct']}/{s['columns_with_truth']} columns with truth -> {out}")
    print(json.dumps(_jsonable(s)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("reference", "run", "label"))
    ap.add_argument("--policy", choices=POLICIES)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--out", help="run: output name under drone/twin/")
    ap.add_argument("--run", help="label: the run's name")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.cmd == "reference":
        cmd_reference(a.device)
    elif a.cmd == "run":
        if not a.policy or not a.out:
            raise SystemExit("run needs --policy and --out")
        cmd_run(a.policy, a.seed, a.out, a.device)
    else:
        if not a.run:
            raise SystemExit("label needs --run")
        cmd_label(a.run, a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
