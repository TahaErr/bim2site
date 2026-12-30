"""twin_ablation.py -- CMP 728: the ablation twin 'v1f' (protocol D36, Section 19): the leaky cloud with the v2 filters.

NEW file, written 2026-11-28 for the design registered in work/out/cmp728/protocol.md Section 19 (D36) before any v2
twin result existed. It imports twin_clean.py (the frozen version of D34) and twin_prep.py (unchanged) and changes
neither; it refuses to run if either differs from its D34 sha256. It writes only inside work/out/cmp728/twin_v1f/
('prep') and work/out/cmp728/dev/twin_v1f_build/ ('compare'); every path inside the v1 twin folder
(work/out/cmp728/twin/) or the v2 twin folder (work/out/cmp728/twin_v2/) is refused. Nobody views an image: frames
are copied and hashed by code only; no pixel is decoded here.

Changed after the review of the build (2026-11-28, before any v1f training): prep.json's comparison with the v2
written set also records the two parts of the D36 contrast v2 - v1f that are not held-out information (the 600,000-
point draws are not coupled; v2-written tracks without a held-out element that only v2's re-triangulated position
keeps), with the disclosure note CONTRAST_NOTE. The filters, the subsample and every data file Brush reads are
unchanged.

Purpose (D36): split a v2 - v1 difference into its two parts. v1f - v1 = the stricter point filtering (plus the
one-frame holdout fix on Kat_2); v2 - v1f = the held-out observations in the initial cloud alone.

Design
1. Training set = exactly the v2 training set. cameras.txt and images.txt are byte copies of
   work/out/cmp728/twin_v2/data_<fc>/sparse/0/ and must also equal what twin_clean's writers give from the model and
   the v2 holdout; images/ holds the same kept frames, copied from work/frames/Kat_<fc>/ (twin_clean.copy_frames) and
   checked by sha256 against the source frames and against the v2 copies. Before anything is read from it, the v2
   data folder must pass 'twin_clean.py verify'. The v2 holdout file is recomputed from the v2 rule (equal), and a
   byte copy is written to work/out/cmp728/twin_v1f/holdout_<fc>.txt (twin_eval.py and twin_diag.py read
   <twin root>/holdout_<fc>.txt).
2. Initial cloud = the original SfM points (pycolmap.Reconstruction of work/sfm/K2A_<fc>_gate_a/sparse/0, read-only;
   the COLMAP database is never opened) with their ORIGINAL positions and colours. Both were estimated by the
   original SfM from ALL frames, held-out ones included: by design this is the leaky cloud. Nothing is re-estimated.
   A point is kept iff, evaluated on ALL its track elements (held-out ones included) at its original position:
   (a) >= 2 distinct images;
   (b) positive depth (z > 0) in every observing view;
   (c) reprojection error <= 2.0 px in EVERY observation: pixel error in the original (distorted) frame with the full
       OPENCV model, measured exactly as twin_clean.solve_batch measures it (twin_clean.apply_pose, then pycolmap
       camera.img_from_cam with check_cheirality=False; twin_clean.project_opencv cross-checks every projection in
       front of the camera);
   (d) largest pairwise triangulation angle >= 2.0 deg (twin_clean.max_pair_angles over the observing camera
       centres: the plain angle, 0-180 deg; how many decisions COLMAP's folded angle would change is reported).
   The checks are applied in this order for the status label; the independent failure counts are reported too.
   Counting as in twin_clean: observations are TRACK ELEMENTS (two keypoints of one track in one frame count twice in
   the mean error); 'distinct images' counts frames. A track seen in one frame only is labelled
   fewer_than_2_distinct_images whatever its other values (its largest ray angle is 0, so it would fail (d) anyway,
   which prep asserts).
3. The surviving points are subsampled to 600,000 with twin_clean.subsample_ids (numpy default_rng(20261128).choice
   over the sorted surviving original point3D ids: twin_prep.make's rule with max_points 600000) and written with
   twin_clean.points3d_text (twin_prep.make's line format, text mode as twin_prep.make writes). The error column is
   the mean reprojection error over all observations (track elements). Position and colour of every written point are
   checked against rec.points3D one by one.
4. Side files: points_source.npz (per written point: original id, original position and colour, element and
   distinct-image counts, held-out element and image counts, whether the track had a held-out element, max and mean
   reprojection error, COLMAP's stored error, largest angle plain and folded, smallest depth), written with fixed zip
   timestamps; prep.json (counts through every filter, status counts, statistics, the comparison with the v2 written
   set with the contrast disclosure, every copy and identity check, the residual note, input and output sha256,
   script sha256, timing).
   Write order as in twin_clean: everything is built and checked in memory first; an existing prep.json is removed
   before the first data file is written and prep.json is written last.
   Deterministic: the inputs are fixed files, the filters are elementwise numpy and pycolmap, the subsample has a
   fixed seed, the npz has fixed timestamps; timings are the only varying part of prep.json ('timing').
5. 'verify' checks a v1f data folder before Brush: the data files against prep.json; every recorded input unchanged;
   this script and the imported scripts unchanged; cameras.txt and images.txt byte-identical to the v2 folder; the
   images/ file list equal to images.txt and to the v2 images/ list, every frame's sha256 equal to the v2 copy and to
   the recorded list; no held-out frame anywhere; points3D.txt equal to the text rebuilt from points_source.npz; the
   holdout copy byte-identical to the v2 holdout file; the v2 folder itself passes 'twin_clean.py verify'. Exit 1 on
   any problem. Writes nothing.
6. 'compare' (exploratory, writes work/out/cmp728/dev/twin_v1f_build/compare_<fc>.json): the overlap of the v1, v2
   and v1f written point sets by original point3D id (v1's ids are recomputed with twin_prep.make's rule and checked
   against v1's points3D.txt), and the per-view frustum coverage of v1f (and v2) points over v1 points: pinhole
   projection with fx, fy, cx, cy, z > 0, 0 <= u < 1920 and 0 <= v < 1080, for the floor's test views
   (selection.csv) and for every 10th kept frame (D35 d's definition).

CLI
  python -B scripts/cmp728/twin_ablation.py prep --floor 1d|2d
  python -B scripts/cmp728/twin_ablation.py verify --floor 1d|2d [--data DIR --v2-data DIR]
  python -B scripts/cmp728/twin_ablation.py compare --floor 1d|2d [--out FILE]
Every self-check raises on violation.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only; nothing here uses a GPU
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_clean as TC  # noqa: E402  (frozen, D34; imported, never changed)
import twin_prep as TP  # noqa: E402   (unchanged)

ROOT = TC.ROOT
OUT = TC.OUT
V1_ROOT = TC.V1_ROOT
V2_ROOT = TC.V2_ROOT
V1F_ROOT = os.path.join(OUT, "twin_v1f")
SCRATCH = os.path.join(OUT, "dev", "twin_v1f_build")
FLOORS = TC.FLOORS
FROZEN_SHA256 = {"twin_clean.py": "52d6bbbd58ca0ecaccb407ab0f16f64b1fa1fd80bf1cdab60f531e8b62a91c4a",
                 "twin_prep.py": "6cdbe4fda0fb3daba8053638ec0d15a4ca9947bf668307daa59a16d1461d2418"}   # protocol D34
ERR_MAX_PX = TC.ERR_MAX_PX            # 2.0 px, every observation
MIN_ANGLE_DEG = TC.MIN_ANGLE_DEG      # 2.0 deg, largest pairwise angle
MAX_POINTS = TC.MAX_POINTS            # 600,000
SEED = TC.SEED                        # 20261128
POS_TOL_SFM = 1e-6                    # twin_clean's documented reproduction tolerance (share_pos_change_below_1e-6_sfm)
FRUSTUM_WH = (1920, 1080)             # D35 d's coverage definition: pinhole, z > 0, inside 1920x1080

V_KEPT, V_ONE_IMAGE, V_NOT_FINITE, V_DEPTH, V_ERROR, V_ANGLE = 0, 1, 2, 3, 4, 5
V_NAMES = {V_KEPT: "kept", V_ONE_IMAGE: "fewer_than_2_distinct_images", V_NOT_FINITE: "position_not_finite",
           V_DEPTH: "non_positive_depth", V_ERROR: "reprojection_gt_2px", V_ANGLE: "angle_lt_2deg"}
V_ORDER = (V_KEPT, V_ONE_IMAGE, V_NOT_FINITE, V_DEPTH, V_ERROR, V_ANGLE)          # the order of the checks
# twin_clean's status -> the v1f label of the same check (for a track without a held-out element; ST_LT2 can then
# only mean a one-element track, which has fewer than 2 distinct images)
FROM_V2 = {TC.ST_KEPT: V_KEPT, TC.ST_ONE_IMAGE: V_ONE_IMAGE, TC.ST_LT2: V_ONE_IMAGE, TC.ST_LINEAR: V_NOT_FINITE,
           TC.ST_DEPTH: V_DEPTH, TC.ST_ERROR: V_ERROR, TC.ST_ANGLE: V_ANGLE}
DATA_FILES = TC.DATA_FILES            # cameras.txt, images.txt, points3D.txt, points_source.npz
COPIED_FROM_V2 = ("cameras.txt", "images.txt")
RESIDUAL_NOTE = (
    "By design (D36) the position and the colour of every written point are the original SfM estimates, which the "
    "original SfM made from ALL frames, held-out ones included (the leaky cloud), and the four filters are evaluated "
    "on all observations, held-out ones included. v1f therefore keeps the held-out information in the initial cloud "
    "that v2 removes; it differs from v2 only in points3D.txt (and the side files points_source.npz and prep.json). "
    "The residual limitations of v2 (poses, camera and track linkage from the full SfM) apply to v1f as well.")
CONTRAST_NOTE = (
    "D36 reads v2 - v1f as the effect of the held-out observations in the initial cloud alone. Two parts of it are "
    "not held-out information and are disclosed next to the v1, v1f and v2 numbers (review of the v1f build). "
    "(1) The subsample draw: the registered rule (default_rng(20261128).choice over the sorted surviving ids) draws "
    "600,000 points from survivor sets of different sizes, so the v1f draw is not coupled to the v2 draw: compare "
    "n_common with expected_n_common_if_the_v1f_draw_were_independent_of_v2; "
    "n_v2_written_passing_the_v1f_filters_not_drawn v2-written points pass the v1f filters and are missing from v1f "
    "by the draw alone. (2) The position: n_v2_written_dropped_by_the_v1f_filters.without_a_heldout_element "
    "v2-written points never had a held-out element; v1f drops them only because it judges them at COLMAP's original "
    "position instead of v2's re-triangulated one (same observations, same filters; "
    "v1f_status_of_v2_written_dropped_without_a_heldout_element names the failed check). No repeated draw is "
    "registered, so the size of (1) on the twin metrics is not measured.")


# ----------------------------------------------------------------------------------------------------- utilities
def check_frozen():
    """The imported scripts must be the frozen versions of D34."""
    got = {"twin_clean.py": TC.sha256_file(os.path.abspath(TC.__file__)),
           "twin_prep.py": TC.sha256_file(os.path.abspath(TP.__file__))}
    if got != FROZEN_SHA256:
        raise SystemExit("twin_clean.py / twin_prep.py differ from their D34 sha256: %s" % got)
    return got


def guard_write(path, allowed=V1F_ROOT):
    """Writes go only below `allowed`; the v1 and v2 twin folders are refused whatever `allowed` is."""
    if TC.inside(path, V1_ROOT) or TC.inside(path, V2_ROOT):
        raise SystemExit("refusing to write inside the v1 or v2 twin folder: %s" % path)
    if not TC.inside(path, allowed):
        raise SystemExit("refusing to write outside %s: %s" % (TC.rel(allowed), path))


def write_text(path, text, allowed=V1F_ROOT):
    guard_write(path, allowed)
    TC.write_text(path, text)


def write_bytes(path, data, allowed=V1F_ROOT):
    guard_write(path, allowed)
    TC.write_bytes(path, data)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_text(path):
    """Universal newlines (CRLF reads as '\\n'), as twin_clean reads back what it wrote."""
    with open(path, encoding="utf-8") as f:
        return f.read()


def images_txt_names(text):
    return [l.split()[-1] for l in text.splitlines() if l.strip() and not l.startswith("#")]


def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*a, **k)
    return out, buf.getvalue()


def load_npz(path):
    """All arrays of an npz, copied out; the file is closed on return (no handle stays open on another queue's file)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def name_hash_digest(lines):
    """twin_clean.copy_frames' digest of the 'sha256  name' list."""
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


# ------------------------------------------------------------------------------------- the filters at fixed points
def measure_batch(R, t, C, uv, X, params, camera):
    """twin_clean.solve_batch's measurement, at GIVEN positions (nothing is estimated): B tracks with n observations
    each; R (B, n, 3, 3), t (B, n, 3), C (B, n, 3), uv (B, n, 2), X (B, 3)."""
    n = R.shape[1]
    Xc = TC.apply_pose(R, t, X)
    depth = Xc[..., 2]
    proj = np.asarray(camera.img_from_cam(np.ascontiguousarray(Xc.reshape(-1, 3)), check_cheirality=False),
                      np.float64).reshape(-1, n, 2)
    err = np.sqrt(((proj - uv) ** 2).sum(axis=-1))
    front = depth > 0
    proj_diff = 0.0
    if front.any():
        proj_diff = float(np.abs(TC.project_opencv(params, Xc) - proj).max(axis=-1)[front].max())
    ang, angf = TC.max_pair_angles(X, C)
    return {"min_depth": depth.min(axis=1), "err_max": err.max(axis=1), "err_mean": err.sum(axis=1) / n,
            "ang": ang, "angf": angf, "proj_diff": proj_diff}


def fixed_filters(obs_pid, obs_row, obs_xy, img_R, img_t, X, camera, pids=None, img_held=None,
                  err_max_px=ERR_MAX_PX, min_angle_deg=MIN_ANGLE_DEG):
    """The v2 filters evaluated at FIXED positions X (aligned with `pids`) over ALL observations, held-out ones
    included (img_held only counts them).

    obs_pid (M,), obs_row (M,), obs_xy (M, 2) distorted pixel coordinates, sorted by (point id, image row) as
    twin_clean.extract returns them; img_R (I, 3, 3), img_t (I, 3) cam_from_world; camera: the OPENCV
    pycolmap.Camera. Returns per-point arrays aligned with `pids` (sorted unique ids)."""
    params = TC.camera_params(camera)
    obs_pid = np.asarray(obs_pid, np.int64)
    obs_row = np.asarray(obs_row, np.int64)
    obs_xy = np.asarray(obs_xy, np.float64).reshape(-1, 2)
    img_R = np.asarray(img_R, np.float64)
    img_t = np.asarray(img_t, np.float64)
    if not np.array_equal(np.lexsort((obs_row, obs_pid)), np.arange(len(obs_pid))):
        raise ValueError("observations must be sorted by (point id, image row)")
    pids = np.unique(obs_pid) if pids is None else np.asarray(pids, np.int64)
    if pids.size > 1 and np.any(np.diff(pids) <= 0):
        raise ValueError("pids must be sorted and unique")
    X = np.asarray(X, np.float64).reshape(-1, 3)
    if X.shape[0] != pids.size:
        raise ValueError("X must have one row per point id")
    tix = np.searchsorted(pids, obs_pid)
    if obs_pid.size and (tix.max() >= pids.size or not np.array_equal(pids[tix], obs_pid)):
        raise ValueError("an observation refers to an unknown point id")
    P = pids.size
    held = np.zeros(img_R.shape[0], bool) if img_held is None else np.asarray(img_held, bool)
    if held.shape != (img_R.shape[0],):
        raise ValueError("img_held must have one entry per image")
    n_obs = np.bincount(tix, minlength=P)
    first = np.ones(obs_pid.size, bool)                 # first element of each (point, image) group
    first[1:] = (obs_pid[1:] != obs_pid[:-1]) | (obs_row[1:] != obs_row[:-1])
    ho = held[obs_row]
    n_img = np.bincount(tix[first], minlength=P)
    n_obs_held = np.bincount(tix[ho], minlength=P)
    n_img_held = np.bincount(tix[first & ho], minlength=P)
    ostart = np.cumsum(n_obs) - n_obs
    img_C = TC.centres(img_R, img_t)
    res = {"pids": pids, "n_obs": n_obs, "n_img": n_img, "n_obs_held": n_obs_held, "n_img_held": n_img_held,
           "min_depth": np.full(P, np.nan), "err_max": np.full(P, np.nan), "err_mean": np.full(P, np.nan),
           "ang": np.full(P, np.nan), "angf": np.full(P, np.nan)}
    checks = {"projection_numpy_vs_pycolmap_max_px": 0.0, "n_batches": 0}
    fin = np.isfinite(X).all(axis=1)
    todo = np.flatnonzero((n_obs >= 1) & fin)
    for n in np.unique(n_obs[todo]):
        n = int(n)
        tr = todo[n_obs[todo] == n]
        step = max(1, min(TC.CHUNK_OBS // n, TC.CHUNK_PAIRS // (n * n)))
        for s in range(0, tr.size, step):
            tt = tr[s:s + step]
            pos = ostart[tt][:, None] + np.arange(n)
            rows = obs_row[pos]
            o = measure_batch(img_R[rows], img_t[rows], img_C[rows], obs_xy[pos], X[tt], params, camera)
            for k in ("min_depth", "err_max", "err_mean", "ang", "angf"):
                res[k][tt] = o[k]
            checks["projection_numpy_vs_pycolmap_max_px"] = max(checks["projection_numpy_vs_pycolmap_max_px"],
                                                               o["proj_diff"])
            checks["n_batches"] += 1
    two = n_img >= 2
    with np.errstate(invalid="ignore"):
        depth_ok = res["min_depth"] > 0
        err_ok = res["err_max"] <= err_max_px
        ang_ok = res["ang"] >= min_angle_deg
        angf_ok = res["angf"] >= min_angle_deg
    st = np.full(P, V_ONE_IMAGE, np.int8)
    st[two] = V_NOT_FINITE
    st[two & fin] = V_DEPTH
    st[two & fin & depth_ok] = V_ERROR
    st[two & fin & depth_ok & err_ok] = V_ANGLE
    st[two & fin & depth_ok & err_ok & ang_ok] = V_KEPT
    tf = two & fin
    res["status"] = st
    res["checks"] = checks
    res["indep"] = {"non_positive_depth": int((tf & ~depth_ok).sum()), "reprojection_gt_2px": int((tf & ~err_ok).sum()),
                    "angle_lt_2deg": int((tf & ~ang_ok).sum())}
    res["folded_angle_changes_decision"] = int((tf & depth_ok & err_ok & (ang_ok != angf_ok)).sum())
    res["n_one_image_tracks_passing_the_other_filters"] = int((~two & fin & depth_ok & err_ok & ang_ok).sum())
    res["n_not_finite"] = int((~fin).sum())
    return res


def counts_through_filters(res):
    st = res["status"]
    return {"points_original": int(st.size),
            "after_ge2_distinct_images": int((st != V_ONE_IMAGE).sum()),
            "after_finite_position": int(np.isin(st, (V_DEPTH, V_ERROR, V_ANGLE, V_KEPT)).sum()),
            "after_positive_depth": int(np.isin(st, (V_ERROR, V_ANGLE, V_KEPT)).sum()),
            "after_reprojection_le_2px": int(np.isin(st, (V_ANGLE, V_KEPT)).sum()),
            "after_angle_ge_2deg": int((st == V_KEPT).sum())}


def status_counts(st, mask=None):
    s = st if mask is None else st[mask]
    return {V_NAMES[k]: int((s == k).sum()) for k in V_ORDER}


# ------------------------------------------------------------------------------------------------------------ prep
def prep(fc):
    timing = {}
    t_all = time.time()
    frozen = check_frozen()
    script = os.path.abspath(__file__)
    out = os.path.join(V1F_ROOT, "data_%s" % fc)
    guard_write(out)
    sp = os.path.join(out, "sparse", "0")
    im_dir = os.path.join(out, "images")
    d2 = os.path.join(V2_ROOT, "data_%s" % fc)
    sp2 = os.path.join(d2, "sparse", "0")
    im2 = os.path.join(d2, "images")
    hold_path = os.path.join(V2_ROOT, "holdout_%s.txt" % fc)
    hold_copy = os.path.join(V1F_ROOT, "holdout_%s.txt" % fc)
    # 1. the v2 data folder must be complete and consistent before anything is read from it
    t0 = time.time()
    try:
        v2_verify, _ = quiet(TC.verify, fc)
    except SystemExit as e:
        raise SystemExit("the v2 data folder %s does not pass 'twin_clean.py verify' (%s); v1f needs the final v2 "
                         "training set" % (TC.rel(d2), e))
    with open(os.path.join(d2, "prep.json"), encoding="utf-8") as f:
        v2_info = json.load(f)
    v2_prep_json_sha = TC.sha256_file(os.path.join(d2, "prep.json"))
    timing["v2_verify_s"] = time.time() - t0
    if v2_info.get("floor") != fc or v2_info.get("holdout_file") != TC.rel(hold_path):
        raise SystemExit("v2 prep.json is for floor %r / holdout %r" % (v2_info.get("floor"), v2_info.get("holdout_file")))
    # 2. the model (read-only), the camera and the v2 holdout (recomputed from the v2 rule)
    t0 = time.time()
    rec = TP.load(fc)
    timing["load_model_s"] = time.time() - t0
    med, npc = TP.check_poses(rec)
    if med > 3.0:
        raise RuntimeError("pose conversion check failed: median reprojection %.2f px" % med)
    cams = list(rec.cameras.values())
    if len(cams) != 1:
        raise RuntimeError("expected one camera, found %d" % len(cams))
    cam = cams[0]
    TC.camera_params(cam)
    imgs = sorted(rec.images.values(), key=lambda i: i.name)
    names = [im.name for im in imgs]
    if any(im.camera_id != cam.camera_id for im in imgs):
        raise RuntimeError("an image uses another camera")
    held = TC.read_list(hold_path)
    if held != TC.floor_holdout(fc, names, TC.read_selection()[fc])[0]:
        raise SystemExit("%s does not match the v2 rule" % TC.rel(hold_path))
    hold = set(held)
    img_held = np.array([n in hold for n in names])
    kept_imgs = [im for im in imgs if im.name not in hold]
    kept_names = [im.name for im in kept_imgs]
    # 3. cameras.txt and images.txt: byte copies of v2, equal to twin_clean's writers on the model and the holdout
    v2_bytes = {f: read_bytes(os.path.join(sp2, f)) for f in COPIED_FROM_V2}
    v2_sha = {f: hashlib.sha256(b).hexdigest() for f, b in v2_bytes.items()}
    if any(v2_sha[f] != v2_info["outputs_sha256"][f] for f in COPIED_FROM_V2):
        raise SystemExit("the v2 cameras.txt / images.txt differ from the v2 prep.json")
    rebuilt = {"cameras.txt": TC.cameras_text(cam), "images.txt": TC.images_text(kept_imgs)}
    v2_text = {f: read_text(os.path.join(sp2, f)) for f in COPIED_FROM_V2}
    if any(rebuilt[f] != v2_text[f] for f in COPIED_FROM_V2):
        raise AssertionError("the v2 cameras.txt / images.txt differ from twin_clean's writers on the model")
    if images_txt_names(v2_text["images.txt"]) != kept_names or set(kept_names) & hold:
        raise AssertionError("the v2 images.txt does not list exactly the kept frames")
    v2_dir_names = sorted(os.listdir(im2))
    if v2_dir_names != kept_names:
        raise AssertionError("the v2 images/ does not hold exactly the kept frames")
    hold_bytes = read_bytes(hold_path)
    # 4. the observations of the original tracks and the filters at the original positions
    t0 = time.time()
    ex = TC.extract(rec, imgs)
    timing["extract_s"] = time.time() - t0
    pids = ex["pids"]
    if not np.isfinite(ex["xyz_orig"]).all():
        raise AssertionError("an original position is not finite")
    t0 = time.time()
    res = fixed_filters(ex["obs_pid"], ex["obs_row"], ex["obs_xy"], ex["R"], ex["t"], ex["xyz_orig"], cam,
                        pids=pids, img_held=img_held)
    timing["filters_s"] = time.time() - t0
    if res["checks"]["projection_numpy_vs_pycolmap_max_px"] > 1e-6:
        raise AssertionError("camera model self-check failed: %s" % res["checks"])
    if res["n_one_image_tracks_passing_the_other_filters"]:
        raise AssertionError("a track seen in one frame only passed the depth, error and angle filters")
    if res["n_not_finite"]:
        raise AssertionError("non-finite original positions")
    st = res["status"]
    ok = st == V_KEPT
    ids = TC.subsample_ids(pids[ok])
    if ids.size == 0:
        raise RuntimeError("no point survived")
    wt = np.searchsorted(pids, ids)
    if not np.array_equal(pids[wt], ids) or not ok[wt].all():
        raise AssertionError("subsample picked a non-surviving point")
    X = ex["xyz_orig"][wt]
    rgb = ex["rgb_orig"][wt]
    err_col = res["err_mean"][wt]
    t0 = time.time()
    for k, pid in enumerate(ids.tolist()):             # original position and colour, point by point
        p = rec.points3D[pid]
        if not np.array_equal(np.asarray(p.xyz, np.float64), X[k]) or [int(c) for c in p.color] != rgb[k].tolist():
            raise AssertionError("written point %d is not the original point" % pid)
    timing["original_point_check_s"] = time.time() - t0
    # 5. everything that is written is built and checked in memory first
    p3 = TC.points3d_text(X, rgb, err_col)
    if p3.count("\n") != ids.size + 1:
        raise AssertionError("points3D.txt would have %d lines, expected %d" % (p3.count("\n"), ids.size + 1))
    had = res["n_obs_held"] > 0
    had_w = had[wt]
    arrays = {"point3D_id": ids.astype(np.int64), "xyz": X, "rgb": rgb,
              "n_obs": res["n_obs"][wt].astype(np.int32), "n_img": res["n_img"][wt].astype(np.int32),
              "n_obs_heldout": res["n_obs_held"][wt].astype(np.int32),
              "n_img_heldout": res["n_img_held"][wt].astype(np.int32), "had_heldout_element": had_w,
              "err_max_px": res["err_max"][wt], "err_mean_px": err_col, "err_colmap_px": ex["err_orig"][wt],
              "tri_angle_max_deg": res["ang"][wt], "tri_angle_max_folded_deg": res["angf"][wt],
              "min_depth": res["min_depth"][wt]}
    v2_src = load_npz(os.path.join(d2, "points_source.npz"))
    v2_ids = v2_src["point3D_id"]
    if v2_ids.size > 1 and np.any(np.diff(v2_ids) <= 0):
        raise AssertionError("v2 point ids are not sorted and unique")
    # the D36 contrast v2 - v1f: the v2-written points that differ from v1f by the draw or by the position alone
    v2_t = np.searchsorted(pids, v2_ids)
    if v2_ids.size and (v2_t.max() >= pids.size or not np.array_equal(pids[v2_t], v2_ids)):
        raise AssertionError("a v2 point id is not an original point id")
    v2_pass = ok[v2_t]                                 # v2-written points that pass the v1f filters
    v2_had = had[v2_t]
    if not np.array_equal(v2_had, v2_src["lost_heldout_element"]):
        raise AssertionError("the held-out element flags of v2's written points differ from v2's record")
    if int(v2_pass.sum()) < np.intersect1d(ids, v2_ids).size:
        raise AssertionError("a point written by both does not pass the v1f filters")
    v2_drop_u = ~v2_pass & ~v2_had
    # 6. files: a prep.json of an earlier run must not survive next to newer data files
    t0 = time.time()
    pj = os.path.join(out, "prep.json")
    if os.path.exists(pj):
        guard_write(pj)
        os.remove(pj)
    os.makedirs(sp, exist_ok=True)
    for f in COPIED_FROM_V2:
        write_bytes(os.path.join(sp, f), v2_bytes[f])
    write_text(os.path.join(sp, "points3D.txt"), p3)
    guard_write(os.path.join(out, "points_source.npz"))
    TC.save_npz_fixed(os.path.join(out, "points_source.npz"), arrays)
    write_bytes(hold_copy, hold_bytes)
    timing["write_s"] = time.time() - t0
    t0 = time.time()
    guard_write(im_dir)
    copy_info = TC.copy_frames(os.path.join(ROOT, TP.FRAMES[fc]), im_dir, kept_names, hold)
    timing["copy_images_s"] = time.time() - t0
    # 7. assertions on what was written
    t0 = time.time()
    for f in COPIED_FROM_V2:
        if read_bytes(os.path.join(sp, f)) != v2_bytes[f] or TC.sha256_file(os.path.join(sp, f)) != v2_sha[f]:
            raise AssertionError("%s is not byte-identical to the v2 file" % f)
    if read_text(os.path.join(sp, "points3D.txt")) != p3:
        raise AssertionError("points3D.txt does not read back as built")
    if read_bytes(hold_copy) != hold_bytes:
        raise AssertionError("the holdout copy is not byte-identical to the v2 holdout file")
    on_disk = sorted(os.listdir(im_dir))
    if on_disk != kept_names or set(on_disk) & hold:
        raise AssertionError("images/ does not hold exactly the kept frames")
    lines, n_diff_v2 = [], 0
    for name in kept_names:
        h1 = TC.sha256_file(os.path.join(im_dir, name))
        if h1 != TC.sha256_file(os.path.join(im2, name)):
            n_diff_v2 += 1
        lines.append("%s  %s" % (h1, name))
    if n_diff_v2:
        raise AssertionError("%d frames in images/ differ from the v2 copies" % n_diff_v2)
    digest = name_hash_digest(lines)
    if digest != copy_info["sha256_of_name_hash_list"] or digest != v2_info["images"]["sha256_of_name_hash_list"]:
        raise AssertionError("the images/ hash list differs from the copy record or from the v2 record")
    timing["checks_s"] = time.time() - t0
    # 8. statistics
    lin_cnt = counts_through_filters(res)
    held_obs = int(img_held[ex["obs_row"]].sum())
    counts = {"points_original": lin_cnt["points_original"], "observations_original": int(ex["obs_pid"].size),
              "observations_in_heldout_frames": held_obs, "points_with_a_heldout_element": int(had.sum()),
              "after_ge2_distinct_images": lin_cnt["after_ge2_distinct_images"],
              "after_finite_position": lin_cnt["after_finite_position"],
              "after_positive_depth": lin_cnt["after_positive_depth"],
              "after_reprojection_le_2px": lin_cnt["after_reprojection_le_2px"],
              "after_angle_ge_2deg": lin_cnt["after_angle_ge_2deg"], "written": int(ids.size),
              "written_with_a_heldout_element": int(had_w.sum())}
    sc = status_counts(st)
    if sum(sc.values()) != pids.size:
        raise AssertionError("status counts do not add up")

    def by_type(m):
        return {"n": int(m.sum()), "status": status_counts(st, m),
                "share_kept": float((ok & m).sum() / m.sum()) if m.any() else None}
    in_v2 = np.isin(ids, v2_ids)
    common = np.intersect1d(ids, v2_ids)
    ci2 = np.searchsorted(v2_ids, common)
    v2_lost_c = v2_src["lost_heldout_element"][ci2]
    v2_pc_c = v2_src["pos_change"][ci2]
    s_ok = ok
    info = {
        "floor": fc, "design": "protocol D36 (Section 19): ablation v1f, the leaky cloud with the v2 filters",
        "source": TP.SPARSE[fc], "out": TC.rel(out), "v2_data": TC.rel(d2),
        "n_images_source": len(imgs), "n_images_kept": len(kept_imgs), "n_holdout_requested": len(hold),
        "n_holdout_found": int(img_held.sum()), "n_points": int(ids.size),
        "camera": [int(cam.width), int(cam.height)] + [float(v) for v in list(cam.params)[:4]],
        "camera_model_source": "OPENCV " + " ".join("%.17g" % v for v in cam.params),
        "pose_check_median_px": med, "pose_check_n": npc,
        "method": {
            "training_set": "exactly the v2 training set: cameras.txt and images.txt byte copies of %s/sparse/0, "
                            "images/ the same kept frames copied from %s (sha256 equal to the source and to the v2 "
                            "copies)" % (TC.rel(d2), TP.FRAMES[fc]),
            "initial_cloud": "the original SfM points (pycolmap.Reconstruction of %s, read-only) with their original "
                             "positions and colours; nothing is re-estimated" % TP.SPARSE[fc],
            "observations": "all track elements of the original model, held-out ones included (twin_clean.extract: "
                            "track elements and the images' points2D agree)",
            "filters": ">= 2 distinct images; z > 0 in every observing view; reprojection error <= %.1f px in every "
                       "observation (twin_clean.apply_pose + pycolmap camera.img_from_cam with the full OPENCV model "
                       "against the original pixel coordinates, as twin_clean.solve_batch measures; cross-checked "
                       "with twin_clean.project_opencv); largest pairwise ray angle >= %.1f deg "
                       "(twin_clean.max_pair_angles, plain angle)" % (ERR_MAX_PX, MIN_ANGLE_DEG),
            "counting": "observations are track elements (COLMAP's semantics; the mean error counts a repeated "
                        "frame twice); distinct images count frames",
            "subsample": "twin_clean.subsample_ids: numpy default_rng(%d).choice over the sorted surviving original "
                         "point3D ids, %d points (twin_prep.make's rule)" % (SEED, MAX_POINTS),
            "points3D_txt": "twin_clean.points3d_text (twin_prep.make's line format, text mode); error column = mean "
                            "reprojection error over all observations (track elements)",
            "holdout_copy": "%s is a byte copy of %s (twin_eval.py and twin_diag.py read <twin root>/holdout_<fc>.txt)"
                            % (TC.rel(hold_copy), TC.rel(hold_path))},
        "residual_note": RESIDUAL_NOTE,
        "residual_limitations": TC.RESIDUAL_LIMITATIONS,
        "holdout_file": TC.rel(hold_path),
        "counts": counts, "status_counts": sc,
        "failures_independent_among_ge2_distinct_images": res["indep"],
        "folded_angle_would_change_decision": res["folded_angle_changes_decision"],
        "share_written_points_with_a_heldout_element": float(had_w.mean()),
        "n_written_points_with_a_repeated_frame": int((res["n_img"][wt] < res["n_obs"][wt]).sum()),
        "filter_effect_by_track_type": {
            "note": "v1f evaluates the filters on all observations at the original positions, so a track with a "
                    "held-out element is judged on its held-out observations too (v2 drops them first)",
            "tracks_without_a_heldout_element": by_type(~had),
            "tracks_with_a_heldout_element": by_type(had),
            "share_original_points_surviving": float(s_ok.mean())},
        "stats_written": {"err_max_px": TC.summ(res["err_max"][wt]), "err_mean_px": TC.summ(err_col),
                          "err_mean_minus_colmap_error_px": TC.summ(err_col - ex["err_orig"][wt]),
                          "tri_angle_max_deg": TC.summ(res["ang"][wt]), "n_obs": TC.summ(res["n_obs"][wt]),
                          "n_img": TC.summ(res["n_img"][wt]), "n_obs_heldout": TC.summ(res["n_obs_held"][wt]),
                          "min_depth_sfm": TC.summ(res["min_depth"][wt])},
        "stats_surviving": {"n": int(ok.sum()), "err_max_px": TC.summ(res["err_max"][ok]),
                            "tri_angle_max_deg": TC.summ(res["ang"][ok]),
                            "n_with_a_heldout_element": int((ok & had).sum())},
        "comparison_with_v2_written_set": {
            "note": "by original point3D id; v2's ids from %s/points_source.npz. Both sets are 600,000 draws of the "
                    "same rule from different surviving sets" % TC.rel(d2),
            "n_v2_written": int(v2_ids.size), "n_common": int(common.size),
            "n_v1f_only": int(ids.size - common.size), "n_v2_only": int(v2_ids.size - common.size),
            "share_of_v1f_written_in_v2": float(in_v2.mean()),
            "n_common_whose_track_had_a_heldout_element": int(had[np.searchsorted(pids, common)].sum()),
            "n_common_v2_lost_heldout_element": int(v2_lost_c.sum()),
            "position_v2_minus_original_common_sfm": TC.summ(v2_pc_c),
            "share_common_position_within_1e-6_sfm": float((v2_pc_c < POS_TOL_SFM).mean()) if common.size else None,
            "n_v2_written_passing_the_v1f_filters": int(v2_pass.sum()),
            "n_v2_written_passing_the_v1f_filters_not_drawn": int(v2_pass.sum() - common.size),
            "n_v2_written_dropped_by_the_v1f_filters": {"with_a_heldout_element": int((~v2_pass & v2_had).sum()),
                                                        "without_a_heldout_element": int(v2_drop_u.sum())},
            "v1f_status_of_v2_written_dropped_without_a_heldout_element": status_counts(st[v2_t], v2_drop_u),
            "expected_n_common_if_the_v1f_draw_were_independent_of_v2": float(v2_pass.sum() * ids.size / ok.sum()),
            "contrast_disclosure": CONTRAST_NOTE},
        "identity_with_v2": {
            "cameras.txt": {"v2_sha256": v2_sha["cameras.txt"], "byte_identical": True,
                            "equals_twin_clean_cameras_text_of_the_model": True},
            "images.txt": {"v2_sha256": v2_sha["images.txt"], "byte_identical": True,
                           "equals_twin_clean_images_text_of_the_kept_frames": True,
                           "lists_exactly_the_kept_frames": True, "no_heldout_name": True},
            "images_dir": {"n": len(kept_names), "same_names_as_v2_images_dir": True,
                           "every_sha256_equal_to_the_v2_copy": True, "every_sha256_equal_to_the_source_frame": True,
                           "sha256_of_name_hash_list": digest, "equals_v2_prep_json": True, "no_heldout_name": True},
            "holdout": {"file": TC.rel(hold_copy), "byte_identical_to": TC.rel(hold_path),
                        "recomputed_from_the_v2_rule": True},
            "v2_verify": v2_verify,
            "v2_prep_json_sha256_at_prep": v2_prep_json_sha,
            "v2_prep_json_script_sha256": v2_info.get("script_sha256")},
        "images": copy_info,
        "holdout_copy": {"file": TC.rel(hold_copy), "sha256": TC.sha256_file(hold_copy)},
        "selfchecks": dict(res["checks"], track_and_image_observations_equal=True,
                           camera_centre_vs_projection_center_max=ex["centre_check_max"],
                           one_image_tracks_passing_the_other_filters=res["n_one_image_tracks_passing_the_other_filters"],
                           written_points_equal_rec_points3D_one_by_one=True, files_read_back_as_built=True,
                           original_positions_finite=True),
        "inputs_sha256": {TC.rel(os.path.join(ROOT, TP.SPARSE[fc], f)): TC.sha256_file(os.path.join(ROOT, TP.SPARSE[fc], f))
                          for f in sorted(os.listdir(os.path.join(ROOT, TP.SPARSE[fc])))},
        "outputs_sha256": {},
        "script": TC.rel(script), "script_sha256": TC.sha256_file(script),
        "imported_sha256": frozen,
    }
    info["inputs_sha256"][TC.rel(TC.SEL)] = TC.sha256_file(TC.SEL)
    info["inputs_sha256"][TC.rel(hold_path)] = TC.sha256_file(hold_path)
    for f in COPIED_FROM_V2:
        info["inputs_sha256"][TC.rel(os.path.join(sp2, f))] = v2_sha[f]
    info["inputs_sha256"][TC.rel(os.path.join(d2, "points_source.npz"))] = TC.sha256_file(os.path.join(d2, "points_source.npz"))
    for f in DATA_FILES:
        info["outputs_sha256"][f] = TC.sha256_file(os.path.join(out, f) if f.endswith(".npz") else os.path.join(sp, f))
    timing["total_s"] = time.time() - t_all
    info["timing"] = timing
    write_text(pj, json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("floor", "n_images_kept", "n_holdout_found", "counts", "status_counts",
                                           "share_written_points_with_a_heldout_element",
                                           "comparison_with_v2_written_set", "timing")}, indent=1))
    return info


# ---------------------------------------------------------------------------------------------------------- verify
def verify(fc, data_dir=None, v2_dir=None, check_v2=True):
    """Check a v1f data folder against its prep.json and against the v2 folder (for the queue, before Brush). Writes
    nothing; SystemExit(1) with a JSON list of the problems if anything differs. data_dir / v2_dir / check_v2 exist
    for the synthetic test; the queue uses the defaults."""
    d = TC.resolve(data_dir) if data_dir else os.path.join(V1F_ROOT, "data_%s" % fc)
    d2 = TC.resolve(v2_dir) if v2_dir else os.path.join(V2_ROOT, "data_%s" % fc)
    sp, sp2 = os.path.join(d, "sparse", "0"), os.path.join(d2, "sparse", "0")
    im_dir, im2 = os.path.join(d, "images"), os.path.join(d2, "images")
    pj = os.path.join(d, "prep.json")
    if not os.path.isfile(pj):
        raise SystemExit("verify %s: no prep.json (prep did not finish)" % TC.rel(d))
    with open(pj, encoding="utf-8") as f:
        info = json.load(f)
    problems = []
    me = TC.sha256_file(os.path.abspath(__file__))
    try:
        frozen = check_frozen()
    except SystemExit as e:
        frozen = None
        problems.append(str(e))
    if info.get("floor") != fc:
        problems.append("prep.json is for floor %r" % info.get("floor"))
    if info.get("script_sha256") != me:
        problems.append("prep.json was written by twin_ablation.py %s; this file is %s" % (info.get("script_sha256"), me))
    if frozen is not None and info.get("imported_sha256") != frozen:
        problems.append("prep.json records imported scripts %s" % info.get("imported_sha256"))
    if TC.rel(d2) != info.get("v2_data"):
        problems.append("prep.json names the v2 folder %r, checked against %r" % (info.get("v2_data"), TC.rel(d2)))
    outs = info.get("outputs_sha256", {})
    if sorted(outs) != sorted(DATA_FILES):
        problems.append("prep.json records outputs %s" % sorted(outs))
    for f in DATA_FILES:
        p = os.path.join(d, f) if f.endswith(".npz") else os.path.join(sp, f)
        if not os.path.isfile(p) or TC.sha256_file(p) != outs.get(f):
            problems.append("%s is missing or differs from prep.json" % f)
    for rp, h in sorted(info.get("inputs_sha256", {}).items()):
        p = os.path.join(ROOT, rp)
        if not os.path.isfile(p) or TC.sha256_file(p) != h:
            problems.append("input %s is missing or changed since prep" % rp)
    # byte identity with the v2 training set
    for f in COPIED_FROM_V2:
        a, b = os.path.join(sp, f), os.path.join(sp2, f)
        if not (os.path.isfile(a) and os.path.isfile(b)) or read_bytes(a) != read_bytes(b):
            problems.append("%s is not byte-identical to %s" % (f, TC.rel(b)))
    hold_rel = info.get("holdout_file")
    if not hold_rel or hold_rel not in info.get("inputs_sha256", {}):
        problems.append("prep.json names no hashed holdout file")
        held = set()
    else:
        held = set(TC.read_list(os.path.join(ROOT, hold_rel)))
    hc = info.get("holdout_copy", {})
    hc_path = os.path.join(os.path.dirname(d), "holdout_%s.txt" % fc)
    if hc.get("file") != TC.rel(hc_path):
        problems.append("prep.json records the holdout copy %r, expected %r" % (hc.get("file"), TC.rel(hc_path)))
    if not os.path.isfile(hc_path) or TC.sha256_file(hc_path) != hc.get("sha256") or not hold_rel or \
            not os.path.isfile(os.path.join(ROOT, hold_rel)) or read_bytes(hc_path) != read_bytes(os.path.join(ROOT, hold_rel)):
        problems.append("the holdout copy %s is missing, changed, or not byte-identical to %s" % (TC.rel(hc_path), hold_rel))
    names = []
    if os.path.isfile(os.path.join(sp, "images.txt")):
        names = images_txt_names(read_text(os.path.join(sp, "images.txt")))
    if not names or names != sorted(set(names)):
        problems.append("images.txt lists no frame, or not sorted and unique")
    if set(names) & held:
        problems.append("images.txt lists held-out frames: %s" % sorted(set(names) & held)[:5])
    if len(names) != info.get("n_images_kept"):
        problems.append("images.txt lists %d frames, prep.json %s" % (len(names), info.get("n_images_kept")))
    on_disk = sorted(os.listdir(im_dir)) if os.path.isdir(im_dir) else []
    on_v2 = sorted(os.listdir(im2)) if os.path.isdir(im2) else []
    if on_disk != names:
        problems.append("images/ does not hold exactly the frames of images.txt")
    if on_disk != on_v2:
        problems.append("images/ and the v2 images/ list different files")
    if set(on_disk) & held:
        problems.append("images/ holds held-out frames: %s" % sorted(set(on_disk) & held)[:5])
    od, o2 = set(on_disk), set(on_v2)
    lines, n_diff = [], 0
    for n in names:
        if n not in od:
            continue
        h = TC.sha256_file(os.path.join(im_dir, n))
        lines.append("%s  %s" % (h, n))
        if n not in o2 or TC.sha256_file(os.path.join(im2, n)) != h:
            n_diff += 1
    if n_diff:
        problems.append("%d frames in images/ differ from (or are missing in) the v2 images/" % n_diff)
    if name_hash_digest(lines) != info.get("images", {}).get("sha256_of_name_hash_list"):
        problems.append("the frames in images/ do not hash to the list recorded in prep.json")
    # points3D.txt equals the text rebuilt from points_source.npz
    npz_path, p3_path = os.path.join(d, "points_source.npz"), os.path.join(sp, "points3D.txt")
    if os.path.isfile(npz_path) and os.path.isfile(p3_path):
        try:
            src = load_npz(npz_path)
            ids = src["point3D_id"]
            if ids.size != info.get("n_points") or (ids.size > 1 and np.any(np.diff(ids) <= 0)):
                problems.append("points_source.npz holds %d ids (sorted unique?), prep.json %s" % (ids.size, info.get("n_points")))
            if read_text(p3_path) != TC.points3d_text(src["xyz"], src["rgb"], src["err_mean_px"]):
                problems.append("points3D.txt differs from the text rebuilt from points_source.npz")
        except Exception as e:                       # noqa: BLE001  (any unreadable or inconsistent file is a problem)
            problems.append("points_source.npz unreadable or inconsistent: %r" % (e,))
    v2_ok = None
    if check_v2:
        try:
            quiet(TC.verify, fc, d2)
            v2_ok = True
        except SystemExit:
            v2_ok = False
            problems.append("the v2 data folder %s does not pass 'twin_clean.py verify'" % TC.rel(d2))
    out = {"verify": TC.rel(d), "floor": fc, "ok": not problems, "problems": problems, "n_images_txt": len(names),
           "n_images_dir": len(on_disk), "v2_data": TC.rel(d2), "v2_verify_ok": v2_ok, "script_sha256": me}
    print(json.dumps(out, indent=1))
    if problems:
        raise SystemExit(1)
    return out


# --------------------------------------------------------------------------------------------------------- compare
def read_points3d(path):
    """(N, 8) float array of a points3D.txt in twin_prep.make's format (id, x, y, z, r, g, b, error)."""
    with open(path, encoding="utf-8") as f:
        body = [l for l in f.read().splitlines() if l and not l.startswith("#")]
    a = np.array(" ".join(body).split(), dtype=np.float64).reshape(-1, 8)
    if not np.array_equal(a[:, 0], np.arange(1, a.shape[0] + 1)):
        raise AssertionError("%s: point numbers are not 1..N" % path)
    return a


def in_frustum_counts(xyz, R, t, fx, fy, cx, cy, wh=FRUSTUM_WH):
    """Points inside the pinhole frustum of one view: z > 0, 0 <= u < W, 0 <= v < H (no distortion). Elementwise
    (no BLAS), so the counts do not depend on memory alignment."""
    Xc = (xyz[:, None, :] * np.asarray(R, np.float64)[None]).sum(axis=-1) + np.asarray(t, np.float64)
    z = Xc[:, 2]
    front = z > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
    return int((front & (u >= 0) & (u < wh[0]) & (v >= 0) & (v < wh[1])).sum())


def compare(fc, out_json=None):
    """Exploratory comparison of the v1, v2 and v1f written clouds (overlap by original id, frustum coverage)."""
    t0 = time.time()
    check_frozen()
    out_json = TC.resolve(out_json) if out_json else os.path.join(SCRATCH, "compare_%s.json" % fc)
    guard_write(out_json, SCRATCH)
    rec = TP.load(fc)
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = [float(v) for v in list(cam.params)[:4]]
    if (int(cam.width), int(cam.height)) != FRUSTUM_WH:
        raise AssertionError("the camera is not 1920x1080")
    by_name = {im.name: im for im in rec.images.values()}
    paths = {"v1": os.path.join(V1_ROOT, "data_%s" % fc, "sparse", "0", "points3D.txt"),
             "v2": os.path.join(V2_ROOT, "data_%s" % fc, "sparse", "0", "points3D.txt"),
             "v1f": os.path.join(V1F_ROOT, "data_%s" % fc, "sparse", "0", "points3D.txt")}
    pts = {k: read_points3d(p) for k, p in paths.items()}
    # original ids: v1 by twin_prep.make's rule (checked against v1's text), v2 and v1f from points_source.npz
    all_pids = np.array(sorted(rec.points3D.keys()), np.int64)
    v1_ids = TC.subsample_ids(all_pids)
    if v1_ids.size != pts["v1"].shape[0]:
        raise AssertionError("v1 holds %d points, the rule gives %d" % (pts["v1"].shape[0], v1_ids.size))
    v1_xyz = np.array([rec.points3D[int(i)].xyz for i in v1_ids], np.float64)
    v1_txt = TC.points3d_text(v1_xyz, np.zeros((v1_ids.size, 3), np.uint8), np.zeros(v1_ids.size))
    got = [" ".join(l.split()[1:4]) for l in read_text(paths["v1"]).splitlines()[1:]]
    want = [" ".join(l.split()[1:4]) for l in v1_txt.splitlines()[1:]]
    if got != want:
        raise AssertionError("v1's points3D.txt positions do not match twin_prep.make's rule on the model")
    ids = {"v1": v1_ids,
           "v2": load_npz(os.path.join(V2_ROOT, "data_%s" % fc, "points_source.npz"))["point3D_id"],
           "v1f": load_npz(os.path.join(V1F_ROOT, "data_%s" % fc, "points_source.npz"))["point3D_id"]}
    for k in ("v2", "v1f"):
        if ids[k].size != pts[k].shape[0]:
            raise AssertionError("%s: points_source.npz and points3D.txt differ in size" % k)
    # v1f and v1 positions and colours of the common points are the same original values (text tokens)
    c11, i1, if_ = np.intersect1d(ids["v1"], ids["v1f"], return_indices=True)
    same_tok = bool(np.array_equal(pts["v1"][i1, 1:7], pts["v1f"][if_, 1:7]))
    overlap = {"n": {k: int(v.size) for k, v in ids.items()},
               "v1_and_v2": int(np.intersect1d(ids["v1"], ids["v2"]).size),
               "v1_and_v1f": int(c11.size),
               "v2_and_v1f": int(np.intersect1d(ids["v2"], ids["v1f"]).size),
               "all_three": int(np.intersect1d(c11, ids["v2"]).size),
               "v1f_only": int(np.setdiff1d(ids["v1f"], np.union1d(ids["v1"], ids["v2"])).size),
               "v1_v1f_common_same_xyz_rgb_text": same_tok}
    # frustum coverage per view
    sel = sorted(TC.read_selection()[fc])
    kept = images_txt_names(read_text(os.path.join(V1F_ROOT, "data_%s" % fc, "sparse", "0", "images.txt")))
    views = {"test_views": sel, "every_10th_kept_frame": kept[::10]}
    cov = {}
    for vk, vnames in views.items():
        rows = []
        for name in vnames:
            R, t = TP.cam_from_world(by_name[name])
            c = {k: in_frustum_counts(p[:, 1:4], R, t, fx, fy, cx, cy) for k, p in pts.items()}
            rows.append(c)
        n1 = np.array([r["v1"] for r in rows], np.float64)
        ent = {"n_views": len(rows), "n_views_without_v1_points": int((n1 == 0).sum()),
               "v1_points_in_frustum": TC.summ(n1)}
        for k in ("v1f", "v2"):
            nk = np.array([r[k] for r in rows], np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(n1 > 0, nk / n1, np.nan)
            ent["%s_over_v1" % k] = TC.summ(ratio)
            ent["%s_points_in_frustum" % k] = TC.summ(nk)
        ent["per_view"] = [dict(r, frame=n) for r, n in zip(rows, vnames)]
        cov[vk] = ent
    info = {"floor": fc, "note": "EXPLORATORY (D36 reporting aid); numbers only, no image viewed",
            "definition": "share of a cloud's points inside a view's frustum over v1's: pinhole fx, fy, cx, cy of the "
                          "model camera, z > 0, 0 <= u < 1920, 0 <= v < 1080 (D35 d); test views = the floor's "
                          "frames in selection.csv; every 10th kept frame = images.txt[::10]",
            "clouds": {k: TC.rel(p) for k, p in paths.items()},
            "clouds_sha256": {k: TC.sha256_file(p) for k, p in paths.items()},
            "overlap_by_original_point3D_id": overlap, "coverage": cov,
            "script_sha256": TC.sha256_file(os.path.abspath(__file__)), "timing_s": time.time() - t0}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    write_text(out_json, json.dumps(info, indent=1), SCRATCH)
    brief = {vk: {k: (ent["%s_over_v1" % k] or {}).get("median") for k in ("v1f", "v2")} for vk, ent in cov.items()}
    print(json.dumps({"floor": fc, "overlap": overlap, "median_coverage_over_v1": brief, "out": TC.rel(out_json),
                      "timing_s": info["timing_s"]}, indent=1))
    return info


# ------------------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="CMP 728 ablation twin v1f, protocol D36")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="the v1f Brush training set -> work/out/cmp728/twin_v1f/data_<fc>/")
    p.add_argument("--floor", choices=FLOORS, required=True)
    v = sub.add_parser("verify", help="check a v1f data folder against its prep.json and v2 (exit 1 on any difference)")
    v.add_argument("--floor", choices=FLOORS, required=True)
    v.add_argument("--data", help="data folder (default work/out/cmp728/twin_v1f/data_<fc>)")
    v.add_argument("--v2-data", help="v2 data folder (default work/out/cmp728/twin_v2/data_<fc>)")
    c = sub.add_parser("compare", help="overlap and frustum coverage of v1, v2, v1f (exploratory)")
    c.add_argument("--floor", choices=FLOORS, required=True)
    c.add_argument("--out", help="output JSON (default work/out/cmp728/dev/twin_v1f_build/compare_<fc>.json)")
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        prep(a.floor)
    elif a.cmd == "verify":
        verify(a.floor, a.data, a.v2_data)
    else:
        compare(a.floor, a.out)


if __name__ == "__main__":
    main()
