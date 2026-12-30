"""twin_clean.py -- CMP 728: the clean twins (v2): exact holdout, clean initial point cloud, gated twin manifest.

NEW file, written 2026-11-28 for the design registered in work/out/cmp728/protocol.md Section 17 (D33) before any v2
code or output existed. It removes the two twin limitations of Section 13 (items 3 and 4). No v1 file is written:
every output path inside work/out/cmp728/twin/ is refused. Nobody views an image: frames are read by code only (for
colours and hashes); no pixel array is printed and no viewable copy is made outside the twin_v2 data folders.

Design
1. Holdout ('holdout'). The v1 rule is unchanged: every frame of work/out/cmp728/real/selection.csv (column 'frame') of
   a floor, plus every frame of that floor within +-1.00 s of a selected frame, inclusive. The comparison is exact
   now: a frame time is the integer number of hundredths of a second in its name (Kat_<fc>_NNNN_tSSSS.SSs.jpg, exactly
   two decimals, asserted), and a frame is held out iff |t_cs - t_sel_cs| <= 100 for some selected frame of its
   floor. Candidates are the union of the image names of the floor's SfM model work/sfm/K2A_<fc>_gate_a/sparse/0 and
   the frames on disk work/frames/Kat_<fc>/*.jpg (v1's twin_holdout.py listed the frames on disk; every model image
   is on disk and every selected frame must be a model image). The union holds out a superset of both readings; the
   held frames that are not in the model can never be training frames, so the training set is the same either way
   (holdout.json checks that and lists them).
2. Clean initial point cloud ('prep'). From the tracks of the original model (pycolmap.Reconstruction, read-only;
   the COLMAP database is never opened):
   - every track element whose image is held out is dropped; a track is kept only if >= 2 kept elements remain;
   - the track is re-triangulated from its kept elements only, with the fixed poses (cam_from_world of each kept
     image) and the model's OPENCV camera:
     (a) each observation is undistorted with pycolmap camera.cam_from_img (normalized coordinates x/z, y/z);
     (b) linear multi-view DLT (homogeneous): rows x*P3 - P1 and y*P3 - P2 per observation, P = [R | t] after the
         world origin is moved to the mean kept camera centre of the track; the 4x4 normal matrix is accumulated
         and its eigenvector of the smallest eigenvalue is found by cyclic Jacobi rotations (own numpy code;
         pycolmap's triangulate_multi_view_point / estimate_triangulation are NOT used here; the test compares);
     (c) Levenberg-Marquardt refinement (Marquardt diagonal damping, lambda0 1e-4, at most 20 iterations) of the
         sum of squared pixel reprojection errors over the kept observations, with the full OPENCV projection
         (a numpy re-implementation of camera.img_from_cam, checked against pycolmap on every kept observation);
     D33's 'a linear estimate, then nonlinear refinement, on undistorted coordinates' is implemented as specified
     for the build: the linear step uses the undistorted (normalized) coordinates, the refinement and the 2 px
     filter use the pixel reprojection error in the original (distorted) frame with the full OPENCV model;
   - the point is kept iff it has positive depth (z > 0) in every kept view, its reprojection error, computed with
     pycolmap camera.img_from_cam, is <= 2.0 px in EVERY kept observation, and its largest pairwise triangulation
     angle among the kept views is >= 2.0 deg (the plain angle between the two viewing rays, 0-180 deg; how many
     decisions COLMAP's folded angle min(a, 180 - a) would change is reported);
   - counting: kept elements, kept observations, n_obs_kept, the mean error and the colour mean count TRACK
     ELEMENTS, as COLMAP does: two keypoints of one track in the same frame count twice. A track with >= 2 kept
     elements in one frame only cannot be triangulated; it is labelled 'fewer_than_2_distinct_kept_images' (it would
     fail the depth or angle filter anyway, so the written points do not depend on this label), and the number of
     distinct kept frames of every written point is recorded (n_img_kept);
   - colour = mean RGB of the kept frames at the kept observations' original (distorted) pixel coordinates,
     bilinear at (x - 0.5, y - 0.5) (pixel centres at +0.5, as in COLMAP's own colour extraction), clamped at the
     border, mean rounded half up; each kept frame with an observation of a written point is read once by code
     (cv2, raw orientation); a held-out frame is never opened;
   - the surviving points are subsampled to 600,000 with numpy default_rng(20261128).choice over the sorted list of
     their original point3D ids (twin_prep.make's rule with max_points 600000) and written in twin_prep.make's
     points3D.txt line format; the error column is the mean reprojection error of the kept observations.
   Everything else is twin_prep.make with the holdout and max_points 600000: cameras.txt PINHOLE from the first four
   intrinsics, images.txt with the kept frames' poses (same conversion, sorted by name, numbered from 1), only kept
   frames copied to images/. The twin_prep helpers are imported (twin_prep.py is unchanged).
   Deterministic by construction: the triangulation uses elementwise numpy and pycolmap only (no BLAS or LAPACK
   call, whose results can depend on memory alignment), its result per track does not depend on the batch, and
   points_source.npz is written with fixed zip timestamps. Timings are the only varying part of prep.json ('timing').
   Write order: every text file is built and checked in memory first; an existing prep.json is removed before the
   first data file is written and prep.json is written last, so a prep.json exists only next to the data files of
   the run that wrote it ('verify' checks that).
   Residual limitations (cannot be removed without redoing the SfM; listed in prep.json): the poses, the shared
   OPENCV camera and the track linkage come from the original SfM over all frames.
4. Verify ('verify'). Checks a data folder against its prep.json before Brush: the sha256 of cameras.txt,
   images.txt, points3D.txt and points_source.npz, of every recorded input and of this script; images.txt and
   images/ list the same frames, none of them held out; the frames in images/ hash to the recorded list. Exit 1 on
   any problem. Writes nothing.
3. Gated twin manifest ('gated'). DIR/twin_manifest_gated.csv from DIR/twin_manifest.csv (twin_eval.py) and
   work/out/cmp728/real/crops_manifest.csv: the rows with gate_pass == '1', in manifest order, with the columns
   crop_id, variant, floor, tour, column_id, frame, psnr_frame_db, crop_path (= twin_crop_path), sha256; floor, tour
   and column_id come from the real row of the same crop_id. Each gated crop file must exist with that sha256. On the
   v1 root it reproduces work/out/cmp728/twin/twin_manifest_gated.csv byte for byte (shown with --out). An existing
   output with other bytes is an error.

CLI
  python -B scripts/cmp728/twin_clean.py holdout
  python -B scripts/cmp728/twin_clean.py prep --floor 1d|2d [--out DIR --no-images]
  python -B scripts/cmp728/twin_clean.py verify --floor 1d|2d [--data DIR]
  python -B scripts/cmp728/twin_clean.py gated --twin-root DIR [--out FILE]
  (--out for prep writes a check copy without frames; frames are copied only into work/out/cmp728/twin_v2/.)

Outputs
  work/out/cmp728/twin_v2/holdout_<fc>.txt   held-out frame names, sorted, one per line (same format as v1)
  work/out/cmp728/twin_v2/holdout.json       counts, v1 counts and both set differences with names, input hashes
  work/out/cmp728/twin_v2/data_<fc>/sparse/0/{cameras,images,points3D}.txt, images/  (the Brush training set)
  work/out/cmp728/twin_v2/data_<fc>/points_source.npz  per written point: original id, kept/original observation
                                             (element) counts, kept/original distinct frame counts, reprojection
                                             error max/mean, largest angle, position change
  work/out/cmp728/twin_v2/data_<fc>/prep.json  counts through every filter, statistics, self-checks, hashes, timing
  <twin root>/twin_manifest_gated.csv (or --out FILE)
Every self-check raises on violation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import zipfile
from array import array

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only; nothing here uses a GPU
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_prep as TP  # noqa: E402  (helpers only: load, check_poses, cam_from_world, rot_to_quat_wxyz)

ROOT = TP.ROOT
OUT = os.path.join(ROOT, "work", "out", "cmp728")
SEL = os.path.join(OUT, "real", "selection.csv")
REAL_MAN = os.path.join(OUT, "real", "crops_manifest.csv")
V1_ROOT = os.path.join(OUT, "twin")
V2_ROOT = os.path.join(OUT, "twin_v2")
FLOORS = ("1d", "2d")
FLOOR_NAME = {"1d": "Kat_1", "2d": "Kat_2"}

WINDOW_CS = 100                 # +-1.00 s, inclusive, in hundredths of a second
MAX_POINTS = 600_000            # as the v1 run (run_twins.sh --max-points 600000)
SEED = 20261128                 # twin_prep.make's default seed
MIN_KEPT = 2                    # kept track elements needed to re-triangulate
ERR_MAX_PX = 2.0                # reprojection error bound, every kept observation
MIN_ANGLE_DEG = 2.0             # largest pairwise triangulation angle bound
LM_MAX_ITER = 20
LM_LAMBDA0 = 1e-4
JACOBI_SWEEPS = 10
CHUNK_OBS = 400_000             # observations per triangulation batch
CHUNK_PAIRS = 2_000_000         # observation pairs per batch (angle Gram matrices)
GATE_DB = 20.0                  # twin_eval.py's gate (used only to check gate_pass against the rounded PSNR)

NAME_RE = re.compile(r"^Kat_(1d|2d)_(\d+)_t(\d+)\.(\d+)s\.jpg$")
GATED_COLS = ["crop_id", "variant", "floor", "tour", "column_id", "frame", "psnr_frame_db", "crop_path", "sha256"]
ST_KEPT, ST_LT2, ST_LINEAR, ST_DEPTH, ST_ERROR, ST_ANGLE, ST_ONE_IMAGE = 0, 1, 2, 3, 4, 5, 6
STATUS_NAMES = {ST_KEPT: "kept", ST_LT2: "fewer_than_2_kept_elements", ST_LINEAR: "linear_step_not_finite",
                ST_DEPTH: "non_positive_depth", ST_ERROR: "reprojection_gt_2px", ST_ANGLE: "angle_lt_2deg",
                ST_ONE_IMAGE: "fewer_than_2_distinct_kept_images"}
STATUS_ORDER = (ST_KEPT, ST_LT2, ST_ONE_IMAGE, ST_LINEAR, ST_DEPTH, ST_ERROR, ST_ANGLE)    # the order of the checks
D3 = np.arange(3)
RESIDUAL_LIMITATIONS = [
    "poses: the cam_from_world of every kept frame comes from the original SfM bundle adjustment, which used all "
    "frames, held-out ones included (the test-view poses are needed for rendering anyway)",
    "camera: the one shared OPENCV camera (fx, fy, k1, k2, p1, p2; cx, cy fixed at the image centre) comes from the "
    "same bundle adjustment over all frames; it is used for the undistortion, the re-triangulation, the 2 px filter "
    "and cameras.txt (one camera shared by every frame, no view-specific content)",
    "track linkage: which keypoints form a track, and COLMAP's removal of outlier track elements, come from the "
    "original matching and bundle adjustment with all frames"]


# ----------------------------------------------------------------------------------------------------- utilities
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def resolve(p):
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(ROOT, p))


def inside(p, d):
    try:
        a, b = os.path.normcase(os.path.abspath(p)), os.path.normcase(os.path.abspath(d))
        return os.path.commonpath([a, b]) == b
    except ValueError:
        return False


def refuse_v1(path):
    if inside(path, V1_ROOT):
        raise SystemExit("refusing to write inside the v1 twin folder: %s" % path)


def write_text(path, text):
    """Text mode, as twin_prep.make and twin_holdout.py write (CRLF line ends on Windows); atomic."""
    refuse_v1(path)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def write_bytes(path, data):
    refuse_v1(path)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def save_npz_fixed(path, arrays):
    """np.savez equivalent with fixed zip timestamps (np.savez stamps the current time), so equal arrays give
    equal bytes. Readable with np.load."""
    refuse_v1(path)
    with zipfile.ZipFile(path + ".tmp", "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for key, val in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(val), allow_pickle=False)
            zi = zipfile.ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, buf.getvalue())
    os.replace(path + ".tmp", path)


def summ(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    q = np.percentile(v, [0, 10, 50, 90, 99, 100])
    return {"n": int(v.size), "mean": float(v.mean()), "min": float(q[0]), "p10": float(q[1]),
            "median": float(q[2]), "p90": float(q[3]), "p99": float(q[4]), "max": float(q[5])}


# ------------------------------------------------------------------------------------------------------- holdout
def t_cs(name):
    """Frame time in integer hundredths of a second, from 'Kat_<fc>_NNNN_tSSSS.SSs.jpg' (exactly two decimals)."""
    m = NAME_RE.match(name)
    if not m:
        raise ValueError("frame name is not Kat_<fc>_NNNN_tSSSS.SSs.jpg: %r" % name)
    if len(m.group(4)) != 2:
        raise ValueError("frame time must have exactly two decimals: %r" % name)
    return int(m.group(3)) * 100 + int(m.group(4))


def floor_of_name(name):
    m = NAME_RE.match(name)
    if not m:
        raise ValueError("frame name is not Kat_<fc>_NNNN_tSSSS.SSs.jpg: %r" % name)
    return m.group(1)


def nearest_cs(times_cs, sel_cs):
    """|t - nearest selected time| in hundredths, exact integers."""
    tc = np.asarray(times_cs, np.int64)
    sel = np.asarray(sorted(sel_cs), np.int64)
    if sel.size == 0:
        return np.full(tc.shape, np.iinfo(np.int64).max, np.int64)
    i = np.searchsorted(sel, tc)
    lo = sel[np.clip(i - 1, 0, sel.size - 1)]
    hi = sel[np.clip(i, 0, sel.size - 1)]
    return np.minimum(np.abs(tc - lo), np.abs(tc - hi))


def holdout_names(candidates, selected, window_cs=WINDOW_CS):
    """Sorted candidate names within window_cs hundredths (inclusive) of a selected frame. Every selected frame must
    be a candidate."""
    cand = sorted(set(candidates))
    missing = sorted(set(selected) - set(cand))
    if missing:
        raise ValueError("selected frames that are not candidates: %s" % missing[:5])
    sel = {t_cs(n) for n in selected}
    d = nearest_cs([t_cs(n) for n in cand], sel)
    held = [n for n, di in zip(cand, d) if di <= window_cs]
    if not set(selected) <= set(held):
        raise AssertionError("a selected frame is not held out")
    return held


def read_selection(path=SEL):
    chosen = {fc: set() for fc in FLOORS}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            chosen[r["floor_code"]].add(r["frame"])
    return chosen


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def disk_names(fc):
    d = os.path.join(ROOT, TP.FRAMES[fc])
    return sorted(n for n in os.listdir(d) if n.endswith(".jpg"))


def candidate_names(fc, model):
    """The union of the SfM model's image names and the floor's frames on disk (v1's twin_holdout.py listed the
    frames on disk; the task text names the model's images; the union holds out a superset of both, and the frames
    that are not in the model can never be training frames). Every model image must be on disk."""
    disk = disk_names(fc)
    missing = sorted(set(model) - set(disk))
    if missing:
        raise SystemExit("model images missing from %s: %s" % (TP.FRAMES[fc], missing[:3]))
    cand = sorted(set(model) | set(disk))
    bad = [n for n in cand if floor_of_name(n) != fc]
    if bad:
        raise SystemExit("frames of another floor among the %s candidates: %s" % (fc, bad[:3]))
    return cand, disk


def floor_holdout(fc, model, selected):
    """(held names, candidates, frames on disk) of a floor; every selected frame must be a model image."""
    if not set(selected) <= set(model):
        raise SystemExit("selected frames without a pose in the %s model: %s" % (fc, sorted(set(selected) - set(model))[:3]))
    cand, disk = candidate_names(fc, model)
    return holdout_names(cand, selected), cand, disk


def cmd_holdout():
    t0 = time.time()
    os.makedirs(V2_ROOT, exist_ok=True)
    chosen = read_selection()
    info = {"design": "protocol D33 (Section 17): v1 rule, exact integer comparison",
            "rule": "held iff |t_cs - t_sel_cs| <= %d for a selected frame of the floor; t_cs = integer hundredths "
                    "of a second from '_tSSSS.SSs.jpg' (exactly two decimals)" % WINDOW_CS,
            "window_cs": WINDOW_CS,
            "candidates": "union of the image names of the floor's SfM model work/sfm/K2A_<fc>_gate_a/sparse/0 and "
                          "the frames on disk work/frames/Kat_<fc>/*.jpg (v1 listed the frames on disk); every model "
                          "image is on disk and every selected frame is a model image",
            "candidates_note": "the build task named 'the image names of the SfM model (as twin_holdout.py does)', "
                               "but twin_holdout.py lists the frames on disk; the union holds out a superset of both "
                               "readings, equals v1's disk rule, and gives the same training frames under all three "
                               "(floors/<fc>/candidate_readings); held frames outside the model are never training "
                               "frames",
            "selection_csv": rel(SEL), "selection_sha256": sha256_file(SEL),
            "script": rel(os.path.abspath(__file__)), "script_sha256": sha256_file(os.path.abspath(__file__)),
            "floors": {}}
    for fc in FLOORS:
        model = sorted(im.name for im in TP.load(fc).images.values())
        ms = set(model)
        held, cand, disk = floor_holdout(fc, model, chosen[fc])
        hs = set(held)
        sel_cs = {t_cs(n) for n in chosen[fc]}
        d = dict(zip(cand, nearest_cs([t_cs(n) for n in cand], sel_cs).tolist()))
        kept_d = [d[n] for n in cand if n not in hs]
        if kept_d and min(kept_d) <= WINDOW_CS:
            raise AssertionError("a kept frame lies within the window")
        if any(d[n] > WINDOW_CS for n in held):
            raise AssertionError("a held frame lies outside the window")
        v1_path = os.path.join(V1_ROOT, "holdout_%s.txt" % fc)
        v1 = read_list(v1_path)
        v1s = set(v1)
        out_txt = os.path.join(V2_ROOT, "holdout_%s.txt" % fc)
        write_text(out_txt, "\n".join(held) + "\n")
        info["floors"][fc] = {
            "n_candidates": len(cand), "n_sfm_model_images": len(model), "n_frames_on_disk": len(disk),
            "n_disk_frames_not_in_model": len(cand) - len(model),
            "n_selected_frames": len(chosen[fc]), "n_held_out": len(held),
            "n_held_out_in_sfm_model": sum(n in ms for n in held),
            "held_out_not_in_sfm_model": [n for n in held if n not in ms],
            "n_sfm_model_images_kept": sum(n not in hs for n in model),
            "n_held_at_exactly_100cs": sum(d[n] == WINDOW_CS for n in held),
            "min_cs_kept_frame_to_selected": int(min(kept_d)) if kept_d else None,
            "file": rel(out_txt), "file_sha256": sha256_file(out_txt),
            "v1": {"file": rel(v1_path), "sha256": sha256_file(v1_path), "n_held_out": len(v1),
                   "n_held_out_in_sfm_model": sum(n in ms for n in v1)},
            "v2_minus_v1": [{"name": n, "in_sfm_model": n in ms, "cs_to_nearest_selected": int(d[n])}
                            for n in held if n not in v1s],
            "v1_minus_v2": [{"name": n, "in_sfm_model": n in ms,
                             "cs_to_nearest_selected": int(nearest_cs([t_cs(n)], sel_cs)[0])}
                            for n in v1 if n not in hs],
            "same_held_set_with_sfm_model_names_only_as_candidates":
                holdout_names(model, chosen[fc]) == [n for n in held if n in ms],
        }
        # the other two readings of 'candidates', side by side (the training set is the same under all three)
        h_model = holdout_names(model, chosen[fc])
        h_disk = holdout_names(disk, chosen[fc])
        info["floors"][fc]["candidate_readings"] = {
            "model_names_only": {"n_held_out": len(h_model), "minus_v1": sorted(set(h_model) - v1s),
                                 "v1_minus": sorted(v1s - set(h_model)), "equals_v2": h_model == held},
            "disk_frames_only_as_v1_twin_holdout_py": {"n_held_out": len(h_disk),
                                                       "minus_v1": sorted(set(h_disk) - v1s),
                                                       "v1_minus": sorted(v1s - set(h_disk)),
                                                       "equals_v2": h_disk == held},
            "same_training_frames_under_all_three": (
                [n for n in model if n not in set(h_model)] == [n for n in model if n not in set(h_disk)]
                == [n for n in model if n not in hs])}
    info["timing"] = {"total_s": time.time() - t0}
    p = os.path.join(V2_ROOT, "holdout.json")
    write_text(p, json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    return info


# ------------------------------------------------------------------------------------------- camera and geometry
def camera_params(camera):
    name = getattr(camera.model, "name", str(camera.model))
    if name != "OPENCV":
        raise ValueError("camera model %s, expected OPENCV" % name)
    p = np.asarray(camera.params, np.float64)
    if p.shape != (8,):
        raise ValueError("OPENCV camera needs 8 parameters")
    return p


def project_opencv(params, Xc, jac=False):
    """COLMAP's OPENCV projection of camera-frame points (..., 3) to pixels (..., 2); optionally d(u, v)/d(Xc)."""
    fx, fy, cx, cy, k1, k2, p1, p2 = [float(v) for v in params]
    x, y, z = Xc[..., 0], Xc[..., 1], Xc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        a = x / z
        b = y / z
        a2, b2, ab = a * a, b * b, a * b
        r2 = a2 + b2
        radial = k1 * r2 + k2 * r2 * r2
        xd = a + a * radial + 2.0 * p1 * ab + p2 * (r2 + 2.0 * a2)
        yd = b + b * radial + 2.0 * p2 * ab + p1 * (r2 + 2.0 * b2)
        uv = np.stack([fx * xd + cx, fy * yd + cy], axis=-1)
        if not jac:
            return uv
        drad = 2.0 * (k1 + 2.0 * k2 * r2)
        dxa = 1.0 + radial + a2 * drad + 2.0 * p1 * b + 6.0 * p2 * a
        dxb = ab * drad + 2.0 * p1 * a + 2.0 * p2 * b
        dya = ab * drad + 2.0 * p2 * b + 2.0 * p1 * a
        dyb = 1.0 + radial + b2 * drad + 2.0 * p2 * a + 6.0 * p1 * b
        iz = 1.0 / z
        J = np.empty(Xc.shape[:-1] + (2, 3))
        J[..., 0, 0] = fx * dxa * iz
        J[..., 0, 1] = fx * dxb * iz
        J[..., 0, 2] = -fx * (dxa * a + dxb * b) * iz
        J[..., 1, 0] = fy * dya * iz
        J[..., 1, 1] = fy * dyb * iz
        J[..., 1, 2] = -fy * (dya * a + dyb * b) * iz
    return uv, J


def apply_pose(R, t, X):
    """R (B, n, 3, 3), t (B, n, 3), X (B, 3) -> camera-frame points (B, n, 3); elementwise."""
    return (R * X[:, None, None, :]).sum(axis=-1) + t


def centres(R, t):
    """Camera centres -R^T t for R (..., 3, 3), t (..., 3)."""
    return -(R * t[..., :, None]).sum(axis=-2)


def jacobi_eig_sym(M, sweeps=JACOBI_SWEEPS):
    """Eigenvalues (B, n) and eigenvectors (B, n, n; columns) of symmetric (B, n, n) matrices by cyclic Jacobi
    rotations. Elementwise numpy only (deterministic, no LAPACK); each matrix is treated independently."""
    A = np.array(M, dtype=np.float64, copy=True)
    n = A.shape[-1]
    V = np.zeros_like(A)
    V[:, np.arange(n), np.arange(n)] = 1.0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(sweeps):
            for p in range(n - 1):
                for q in range(p + 1, n):
                    apq = A[:, p, q]
                    nz = apq != 0.0
                    theta = (A[:, q, q] - A[:, p, p]) / np.where(nz, 2.0 * apq, 1.0)
                    tt = np.where(theta >= 0.0, 1.0, -1.0) / (np.abs(theta) + np.sqrt(theta * theta + 1.0))
                    tt = np.where(nz, tt, 0.0)
                    c = 1.0 / np.sqrt(tt * tt + 1.0)
                    s = tt * c
                    c1, s1 = c[:, None], s[:, None]
                    ap, aq = A[:, :, p].copy(), A[:, :, q].copy()
                    A[:, :, p] = c1 * ap - s1 * aq
                    A[:, :, q] = s1 * ap + c1 * aq
                    ap, aq = A[:, p, :].copy(), A[:, q, :].copy()
                    A[:, p, :] = c1 * ap - s1 * aq
                    A[:, q, :] = s1 * ap + c1 * aq
                    vp, vq = V[:, :, p].copy(), V[:, :, q].copy()
                    V[:, :, p] = c1 * vp - s1 * vq
                    V[:, :, q] = s1 * vp + c1 * vq
    w = A[:, np.arange(n), np.arange(n)].copy()
    off = A.copy()
    off[:, np.arange(n), np.arange(n)] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = np.sqrt((off * off).sum(axis=(1, 2))) / np.sqrt((A * A).sum(axis=(1, 2)))
    return w, V, resid


def dlt(R, t, C, xn):
    """Homogeneous linear multi-view triangulation of B tracks with n observations each.
    R (B, n, 3, 3), t (B, n, 3) cam_from_world; C (B, n, 3) camera centres; xn (B, n, 2) undistorted normalized
    coordinates. Returns X (B, 3) (inf/nan where the solution is at infinity) and the Jacobi residual (B,)."""
    n = R.shape[1]
    c = C.sum(axis=1) / n                                   # origin shift: mean kept camera centre
    tp = apply_pose(R, t, c)                                # P' = [R | R c + t]
    x, y = xn[..., 0], xn[..., 1]
    r1 = np.empty(R.shape[:2] + (4,))
    r2 = np.empty(R.shape[:2] + (4,))
    r1[..., :3] = x[..., None] * R[..., 2, :] - R[..., 0, :]
    r1[..., 3] = x * tp[..., 2] - tp[..., 0]
    r2[..., :3] = y[..., None] * R[..., 2, :] - R[..., 1, :]
    r2[..., 3] = y * tp[..., 2] - tp[..., 1]
    M = (r1[..., :, None] * r1[..., None, :]).sum(axis=1) + (r2[..., :, None] * r2[..., None, :]).sum(axis=1)
    w, V, resid = jacobi_eig_sym(M)
    k = np.argmin(w, axis=1)
    v = V[np.arange(len(k)), :, k]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = v[:, :3] / v[:, 3:4] + c
    return X, resid


def solve3(A, b):
    """Batched 3x3 solve by the adjugate (elementwise; singular -> inf/nan)."""
    a00, a01, a02 = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    a10, a11, a12 = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    a20, a21, a22 = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12
    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c10 + a02 * c20
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x0 = (c00 * b[:, 0] + c01 * b[:, 1] + c02 * b[:, 2]) / det
        x1 = (c10 * b[:, 0] + c11 * b[:, 1] + c12 * b[:, 2]) / det
        x2 = (c20 * b[:, 0] + c21 * b[:, 1] + c22 * b[:, 2]) / det
    return np.stack([x0, x1, x2], axis=1)


def reproj_cost(R, t, uv, X, params):
    r = project_opencv(params, apply_pose(R, t, X)) - uv
    with np.errstate(over="ignore", invalid="ignore"):
        c = (r * r).sum(axis=(1, 2))
    return np.where(np.isfinite(c), c, np.inf)


def lm_refine(R, t, uv, X0, params, max_iter=LM_MAX_ITER):
    """Levenberg-Marquardt on the pixel reprojection error of each track (3 unknowns per track), batched.
    Returns X (B, 3), iterations (B,), stopped-before-cap flag (B,)."""
    B = X0.shape[0]
    X = np.array(X0, np.float64, copy=True)
    cost = reproj_cost(R, t, uv, X, params)
    lam = np.full(B, LM_LAMBDA0)
    active = np.isfinite(cost)
    n_iter = np.zeros(B, np.int32)
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        Ri, ti, ui, Xi = R[idx], t[idx], uv[idx], X[idx]
        proj, Jc = project_opencv(params, apply_pose(Ri, ti, Xi), jac=True)
        r = proj - ui
        J = (Jc[..., :, :, None] * Ri[..., None, :, :]).sum(axis=-2)          # (b, n, 2, 3) = dJ/dXc . R
        H = (J[..., :, None] * J[..., None, :]).sum(axis=(1, 2))               # (b, 3, 3)
        g = (J * r[..., None]).sum(axis=(1, 2))                                # (b, 3)
        dg = H[:, D3, D3]
        A = H.copy()
        A[:, D3, D3] += lam[idx, None] * (dg + 1e-12 * dg.max(axis=1, keepdims=True))
        step = -solve3(A, g)
        Xn = Xi + step
        cn = reproj_cost(Ri, ti, ui, Xn, params)
        old = cost[idx]
        better = cn < old
        n_iter[idx] += 1
        acc = idx[better]
        X[acc] = Xn[better]
        cost[acc] = cn[better]
        lam[acc] = np.maximum(lam[acc] * 0.1, 1e-15)
        lam[idx[~better]] *= 10.0
        with np.errstate(invalid="ignore"):
            snorm = np.sqrt((step * step).sum(axis=1))
            tiny = ~(snorm > 1e-10 * (1.0 + np.sqrt((Xi * Xi).sum(axis=1))))
            flat = better & ((old - cn) <= 1e-15 * old)
        done = tiny | flat | (lam[idx] > 1e10)
        active[idx[done]] = False
    return X, n_iter, ~active


def max_pair_angles(X, C):
    """Largest pairwise angle (deg) between the viewing rays X - C_i of each track: plain (0-180) and COLMAP's
    folded min(a, 180 - a). X (B, 3), C (B, n, 3)."""
    ray = X[:, None, :] - C
    nrm = np.sqrt((ray * ray).sum(axis=-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        u = ray / nrm[..., None]
    G = (u[:, :, None, 0] * u[:, None, :, 0] + u[:, :, None, 1] * u[:, None, :, 1]
         + u[:, :, None, 2] * u[:, None, :, 2])
    G = np.where(np.isfinite(G), G, 1.0)
    mn = np.clip(G.min(axis=(1, 2)), -1.0, 1.0)
    mna = np.clip(np.abs(G).min(axis=(1, 2)), 0.0, 1.0)
    return np.degrees(np.arccos(mn)), np.degrees(np.arccos(mna))


def solve_batch(R, t, C, xn, uv, params, camera):
    """Triangulate, refine and measure B tracks with n kept observations each."""
    B, n = R.shape[:2]
    X0, jres = dlt(R, t, C, xn)
    lin = np.isfinite(X0).all(axis=1)
    o = {"X0": X0, "lin": lin, "X": np.full((B, 3), np.nan), "n_iter": np.zeros(B, np.int32),
         "conv": np.zeros(B, bool), "min_depth": np.full(B, np.nan), "err_max": np.full(B, np.nan),
         "err_mean": np.full(B, np.nan), "ang": np.full(B, np.nan), "angf": np.full(B, np.nan),
         "jacobi_resid": float(np.max(jres[lin])) if lin.any() else 0.0, "proj_diff": 0.0}
    if not lin.any():
        return o
    Rl, tl, ul, Cl = R[lin], t[lin], uv[lin], C[lin]
    X, it, cv = lm_refine(Rl, tl, ul, X0[lin], params)
    Xc = apply_pose(Rl, tl, X)
    depth = Xc[..., 2]
    proj = np.asarray(camera.img_from_cam(np.ascontiguousarray(Xc.reshape(-1, 3)), check_cheirality=False),
                      np.float64).reshape(-1, n, 2)
    err = np.sqrt(((proj - ul) ** 2).sum(axis=-1))
    front = depth > 0
    if front.any():
        o["proj_diff"] = float(np.abs(project_opencv(params, Xc) - proj).max(axis=-1)[front].max())
    ang, angf = max_pair_angles(X, Cl)
    o["X"][lin] = X
    o["n_iter"][lin] = it
    o["conv"][lin] = cv
    o["min_depth"][lin] = depth.min(axis=1)
    o["err_max"][lin] = err.max(axis=1)
    o["err_mean"][lin] = err.sum(axis=1) / n
    o["ang"][lin] = ang
    o["angf"][lin] = angf
    return o


def clean_points(obs_pid, obs_row, obs_xy, img_R, img_t, img_held, camera, pids=None,
                 err_max_px=ERR_MAX_PX, min_angle_deg=MIN_ANGLE_DEG):
    """Re-triangulate every track from its kept elements only.

    obs_pid (M,) point ids, obs_row (M,) image rows, obs_xy (M, 2) distorted pixel coordinates (COLMAP convention),
    sorted by (point id, image row); img_R (I, 3, 3), img_t (I, 3) cam_from_world; img_held (I,) bool; camera: the
    OPENCV pycolmap.Camera. Observations in held-out images are removed before anything is computed, so their
    coordinates cannot influence any result. Returns per-point arrays aligned with `pids` (sorted unique ids) and the
    positions of the kept observations."""
    params = camera_params(camera)
    obs_pid = np.asarray(obs_pid, np.int64)
    obs_row = np.asarray(obs_row, np.int64)
    obs_xy = np.asarray(obs_xy, np.float64).reshape(-1, 2)
    img_R = np.asarray(img_R, np.float64)
    img_t = np.asarray(img_t, np.float64)
    img_held = np.asarray(img_held, bool)
    if not np.array_equal(np.lexsort((obs_row, obs_pid)), np.arange(len(obs_pid))):
        raise ValueError("observations must be sorted by (point id, image row)")
    pids = np.unique(obs_pid) if pids is None else np.asarray(pids, np.int64)
    if pids.size > 1 and np.any(np.diff(pids) <= 0):
        raise ValueError("pids must be sorted and unique")
    tix = np.searchsorted(pids, obs_pid)
    if obs_pid.size and (tix.max() >= pids.size or not np.array_equal(pids[tix], obs_pid)):
        raise ValueError("an observation refers to an unknown point id")
    P = pids.size
    kept = ~img_held[obs_row]
    n_orig = np.bincount(tix, minlength=P)
    n_kept = np.bincount(tix[kept], minlength=P)
    # distinct frames per track: the first observation of each (point, image) group; a held-out image drops its
    # whole group, so the first kept observation of a kept group is also the group's first observation
    first = np.ones(obs_pid.size, bool)
    first[1:] = (obs_pid[1:] != obs_pid[:-1]) | (obs_row[1:] != obs_row[:-1])
    n_img_orig = np.bincount(tix[first], minlength=P)
    n_img_kept = np.bincount(tix[first & kept], minlength=P)
    kidx = np.flatnonzero(kept)                 # kept observations, still sorted by point
    kstart = np.cumsum(n_kept) - n_kept
    k_row = obs_row[kidx]
    k_xy = obs_xy[kidx]
    img_C = centres(img_R, img_t)
    res = {"pids": pids, "n_orig": n_orig, "n_kept": n_kept, "n_img_orig": n_img_orig, "n_img_kept": n_img_kept,
           "kidx": kidx, "kstart": kstart,
           "status": np.full(P, ST_LT2, np.int8), "X": np.full((P, 3), np.nan), "X0": np.full((P, 3), np.nan),
           "min_depth": np.full(P, np.nan), "err_max": np.full(P, np.nan), "err_mean": np.full(P, np.nan),
           "ang": np.full(P, np.nan), "angf": np.full(P, np.nan), "n_iter": np.zeros(P, np.int32),
           "conv": np.zeros(P, bool), "lin": np.zeros(P, bool)}
    checks = {"undistort_roundtrip_max_px": 0.0, "projection_numpy_vs_pycolmap_max_px": 0.0,
              "jacobi_offdiag_rel_max": 0.0, "n_batches": 0}
    cand = np.flatnonzero(n_kept >= MIN_KEPT)
    need = np.flatnonzero(n_kept[tix[kidx]] >= MIN_KEPT) if kidx.size else np.zeros(0, np.int64)
    xn = np.full((kidx.size, 2), np.nan)
    if need.size:
        xn[need] = np.asarray(camera.cam_from_img(np.ascontiguousarray(k_xy[need])), np.float64)
        if not np.isfinite(xn[need]).all():
            raise RuntimeError("undistortion failed for some observations")
        back = np.asarray(camera.img_from_cam(np.ascontiguousarray(np.c_[xn[need], np.ones(need.size)])),
                          np.float64)
        checks["undistort_roundtrip_max_px"] = float(np.abs(back - k_xy[need]).max())
    for n in np.unique(n_kept[cand]):
        n = int(n)
        tr = cand[n_kept[cand] == n]
        step = max(1, min(CHUNK_OBS // n, CHUNK_PAIRS // (n * n)))
        for s in range(0, tr.size, step):
            tt = tr[s:s + step]
            pos = kstart[tt][:, None] + np.arange(n)
            rows = k_row[pos]
            o = solve_batch(img_R[rows], img_t[rows], img_C[rows], xn[pos], k_xy[pos], params, camera)
            for k in ("X", "X0", "min_depth", "err_max", "err_mean", "ang", "angf", "n_iter", "conv", "lin"):
                res[k][tt] = o[k]
            checks["projection_numpy_vs_pycolmap_max_px"] = max(checks["projection_numpy_vs_pycolmap_max_px"],
                                                               o["proj_diff"])
            checks["jacobi_offdiag_rel_max"] = max(checks["jacobi_offdiag_rel_max"], o["jacobi_resid"])
            checks["n_batches"] += 1
    st = res["status"]
    lin = res["lin"]
    with np.errstate(invalid="ignore"):
        depth_ok = res["min_depth"] > 0
        err_ok = res["err_max"] <= err_max_px
        ang_ok = res["ang"] >= min_angle_deg
    st[cand] = ST_LINEAR
    st[cand[lin[cand]]] = ST_DEPTH
    st[lin & depth_ok] = ST_ERROR
    st[lin & depth_ok & err_ok] = ST_ANGLE
    st[lin & depth_ok & err_ok & ang_ok] = ST_KEPT
    # >= 2 kept elements, but all in one frame: no baseline, never kept. Such a track is triangulated like the others
    # (its DLT solution is that camera's centre, or a point on the common ray), so no other value changes; with the
    # registered 2 deg bound its largest ray angle (0) fails the angle filter anyway, which prep() asserts
    two = n_img_kept >= 2
    one = np.zeros(P, bool)
    one[cand] = ~two[cand]
    res["n_one_frame_tracks_passing_the_other_filters"] = int((st[one] == ST_KEPT).sum())
    st[one] = ST_ONE_IMAGE
    lt = lin & two
    res["checks"] = checks
    res["indep"] = {"non_positive_depth": int((lt & ~depth_ok).sum()), "reprojection_gt_2px": int((lt & ~err_ok).sum()),
                    "angle_lt_2deg": int((lt & ~ang_ok).sum())}
    with np.errstate(invalid="ignore"):
        angf_ok = res["angf"] >= min_angle_deg
    res["folded_angle_changes_decision"] = int((lt & depth_ok & err_ok & (ang_ok != angf_ok)).sum())
    return res


def kept_obs_of(res, tracks):
    """Positions (into the kept-observation arrays) and owner index (0..len(tracks)-1) of the kept observations of
    `tracks`, in track order."""
    nk = res["n_kept"][tracks]
    tot = int(nk.sum())
    first = np.repeat(res["kstart"][tracks], nk)
    within = np.arange(tot) - np.repeat(np.cumsum(nk) - nk, nk)
    return first + within, np.repeat(np.arange(len(tracks)), nk)


def duplicate_separation(res, obs_pid, obs_xy, obs_row):
    """Largest pixel distance between kept observations of one track in the same frame: per track (0 where every
    kept frame holds one observation) and per (track, frame) group with >= 2 kept observations."""
    kidx = res["kidx"]
    P = res["pids"].size
    if kidx.size == 0:
        return np.zeros(P), np.zeros(0)
    k_pid = np.asarray(obs_pid, np.int64)[kidx]
    k_row = np.asarray(obs_row, np.int64)[kidx]
    k_xy = np.asarray(obs_xy, np.float64).reshape(-1, 2)[kidx]
    new = np.ones(kidx.size, bool)
    new[1:] = (k_pid[1:] != k_pid[:-1]) | (k_row[1:] != k_row[:-1])
    gstart = np.flatnonzero(new)
    gsize = np.diff(np.r_[gstart, kidx.size])
    sep = np.zeros(gstart.size)
    pair = np.flatnonzero(gsize == 2)
    a = gstart[pair]
    sep[pair] = np.sqrt(((k_xy[a] - k_xy[a + 1]) ** 2).sum(axis=1))
    for g in np.flatnonzero(gsize > 2):
        pts = k_xy[gstart[g]:gstart[g] + gsize[g]]
        sep[g] = float(np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(axis=-1)).max())
    multi = gsize >= 2
    per_track = np.zeros(P)
    np.maximum.at(per_track, np.searchsorted(res["pids"], k_pid[gstart[multi]]), sep[multi])
    return per_track, sep[multi]


# ------------------------------------------------------------------------------------------------------- colours
def bilinear_rgb(img_bgr, xy):
    """RGB (float) at COLMAP pixel coordinates xy (m, 2) (pixel centres at +0.5): bilinear at (x - 0.5, y - 0.5),
    clamped to the image."""
    H, W = img_bgr.shape[:2]
    u = np.clip(xy[:, 0] - 0.5, 0.0, W - 1.0)
    v = np.clip(xy[:, 1] - 0.5, 0.0, H - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    wx = (u - x0)[:, None]
    wy = (v - y0)[:, None]
    im = img_bgr[:, :, ::-1]
    return (im[y0, x0].astype(np.float64) * ((1.0 - wx) * (1.0 - wy)) + im[y0, x1].astype(np.float64) * (wx * (1.0 - wy))
            + im[y1, x0].astype(np.float64) * ((1.0 - wx) * wy) + im[y1, x1].astype(np.float64) * (wx * wy))


def mean_rgb(samples, owner, n_points):
    cnt = np.bincount(owner, minlength=n_points)
    if n_points and (cnt == 0).any():
        raise RuntimeError("a written point has no kept observation to colour it")
    rgb = np.empty((n_points, 3), np.uint8)
    for ch in range(3):
        m = np.bincount(owner, weights=samples[:, ch], minlength=n_points) / np.maximum(cnt, 1)
        rgb[:, ch] = np.clip(np.floor(m + 0.5), 0, 255).astype(np.uint8)
    return rgb


def frame_colours(frames_dir, names, img_held, rows, xy, owner, n_points, size):
    """Mean RGB per point from its kept observations; each frame is read once; held-out frames are refused."""
    import cv2
    W, H = size
    samples = np.empty((rows.size, 3))
    order = np.argsort(rows, kind="stable")
    cut = np.flatnonzero(np.diff(rows[order])) + 1
    read = []
    for g in (np.split(order, cut) if rows.size else []):
        row = int(rows[g[0]])
        if img_held[row]:
            raise RuntimeError("refusing to read a held-out frame: %s" % names[row])
        img = cv2.imread(os.path.join(frames_dir, names[row]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None or img.shape != (H, W, 3):
            raise RuntimeError("frame %s is unreadable or not %dx%d" % (names[row], W, H))
        samples[g] = bilinear_rgb(img, xy[g])
        read.append(names[row])
    return mean_rgb(samples, owner, n_points), read


# --------------------------------------------------------------------------------------------- model extraction
def extract(rec, imgs):
    """Observation table of the model from its tracks (point id, image row, point2D index), with the pixel
    coordinates of the images' points2D; both sides are cross-checked. Rows follow `imgs` (sorted by name)."""
    I = len(imgs)
    R = np.empty((I, 3, 3))
    t = np.empty((I, 3))
    Cpc = np.empty((I, 3))
    iid = np.array([im.image_id for im in imgs], np.int64)
    for k, im in enumerate(imgs):
        R[k], t[k] = TP.cam_from_world(im)
        Cpc[k] = np.asarray(im.projection_center(), np.float64).reshape(3)
    lut = np.full(int(iid.max()) + 1, -1, np.int64)
    lut[iid] = np.arange(I)
    parts = []
    for k, im in enumerate(imgs):
        idx = np.asarray(im.get_observation_point2D_idxs(), np.int64)
        pts = im.points2D
        xy = np.array([pts[int(i)].xy for i in idx], np.float64).reshape(-1, 2)
        pid = np.array([pts[int(i)].point3D_id for i in idx], np.int64)
        parts.append((pid, np.full(idx.size, k, np.int64), idx, xy))
    i_pid = np.concatenate([p[0] for p in parts])
    i_row = np.concatenate([p[1] for p in parts])
    i_p2 = np.concatenate([p[2] for p in parts])
    i_xy = np.concatenate([p[3] for p in parts])
    t_pid, t_iid, t_p2 = array("q"), array("q"), array("q")
    p_id, p_xyz, p_rgb, p_err = array("q"), array("d"), array("B"), array("d")
    for pid, p in rec.points3D.items():
        p_id.append(pid)
        p_xyz.extend(p.xyz.tolist())
        p_rgb.extend(int(c) for c in p.color)
        p_err.append(float(p.error))
        for e in p.track.elements:
            t_pid.append(pid)
            t_iid.append(e.image_id)
            t_p2.append(e.point2D_idx)
    t_pid = np.frombuffer(t_pid, np.int64)
    t_iid = np.frombuffer(t_iid, np.int64)
    t_p2 = np.frombuffer(t_p2, np.int64)
    if t_iid.size and (t_iid.max() >= lut.size or (lut[t_iid] < 0).any()):
        raise RuntimeError("a track element refers to an unknown image")
    t_row = lut[t_iid]
    ot = np.lexsort((t_p2, t_row, t_pid))
    oi = np.lexsort((i_p2, i_row, i_pid))
    same = (t_pid.size == i_pid.size and np.array_equal(t_pid[ot], i_pid[oi]) and np.array_equal(t_row[ot], i_row[oi])
            and np.array_equal(t_p2[ot], i_p2[oi]))
    if not same:
        raise RuntimeError("the track elements and the images' observations disagree")
    p_id = np.frombuffer(p_id, np.int64)
    po = np.argsort(p_id, kind="stable")
    pids = p_id[po]
    if pids.size > 1 and np.any(np.diff(pids) <= 0):
        raise RuntimeError("duplicate point ids")
    dc = float(np.abs(centres(R, t) - Cpc).max())
    if dc > 1e-6:
        raise RuntimeError("camera centres disagree with projection_center (%.3g)" % dc)
    return {"R": R, "t": t, "obs_pid": t_pid[ot], "obs_row": t_row[ot], "obs_p2": t_p2[ot], "obs_xy": i_xy[oi],
            "pids": pids, "xyz_orig": np.frombuffer(p_xyz, np.float64).reshape(-1, 3)[po],
            "rgb_orig": np.frombuffer(p_rgb, np.uint8).reshape(-1, 3)[po], "err_orig": np.frombuffer(p_err, np.float64)[po],
            "centre_check_max": dc}


# ---------------------------------------------------------------------------------------------------- the writers
def cameras_text(cam):
    fx, fy, cx, cy = list(cam.params)[:4]
    return "# Camera list\n1 PINHOLE %d %d %.6f %.6f %.6f %.6f\n" % (cam.width, cam.height, fx, fy, cx, cy)


def images_text(kept_imgs):
    s = ["# Image list\n"]
    for k, im in enumerate(kept_imgs, 1):
        R, t = TP.cam_from_world(im)
        q = TP.rot_to_quat_wxyz(R)
        s.append("%d %.12f %.12f %.12f %.12f %.9f %.9f %.9f 1 %s\n\n" % (k, *q, *t, im.name))
    return "".join(s)


def points3d_text(xyz, rgb, err):
    s = ["# 3D point list\n"]
    for k, (p, c, e) in enumerate(zip(np.asarray(xyz, np.float64).tolist(), np.asarray(rgb).tolist(),
                                      np.asarray(err, np.float64).tolist()), 1):
        s.append("%d %.6f %.6f %.6f %d %d %d %.4f\n" % (k, p[0], p[1], p[2], c[0], c[1], c[2], e))
    return "".join(s)


def subsample_ids(ids, max_points=MAX_POINTS, seed=SEED):
    """twin_prep.make's rule: ids sorted; if more than max_points, np.sort(default_rng(seed).choice(...))."""
    ids = np.array(sorted(int(i) for i in ids))
    rng = np.random.default_rng(seed)
    if len(ids) > max_points:
        ids = np.sort(rng.choice(ids, max_points, replace=False))
    return ids


def copy_frames(src_dir, dst_dir, kept_names, held):
    os.makedirs(dst_dir, exist_ok=True)
    extra = sorted(set(os.listdir(dst_dir)) - set(kept_names))
    if extra:
        raise SystemExit("%s holds files that are not kept frames: %s" % (dst_dir, extra[:5]))
    lines, n_new, n_old = [], 0, 0
    for name in kept_names:
        if name in held:
            raise RuntimeError("refusing to copy a held-out frame: %s" % name)
        s, d = os.path.join(src_dir, name), os.path.join(dst_dir, name)
        hs = sha256_file(s)
        if os.path.exists(d):
            n_old += 1
        else:
            shutil.copy2(s, d + ".tmp")
            os.replace(d + ".tmp", d)
            n_new += 1
        if sha256_file(d) != hs:
            raise SystemExit("images/%s differs from its source frame" % name)
        lines.append("%s  %s" % (hs, name))
    return {"n_copied": n_new, "n_already_present_identical": n_old,
            "sha256_of_name_hash_list": hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()}


# ------------------------------------------------------------------------------------------------------------ prep
def prep(fc, out=None, copy_images=True):
    timing = {}
    t_all = time.time()
    script = os.path.abspath(__file__)
    out = resolve(out) if out else os.path.join(V2_ROOT, "data_%s" % fc)
    refuse_v1(out)
    if copy_images and not inside(out, V2_ROOT):
        raise SystemExit("frames are copied only into work/out/cmp728/twin_v2/ (use --no-images for a check folder)")
    sp = os.path.join(out, "sparse", "0")
    im_dir = os.path.join(out, "images")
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
    camera_params(cam)
    imgs = sorted(rec.images.values(), key=lambda i: i.name)
    names = [im.name for im in imgs]
    if any(im.camera_id != cam.camera_id for im in imgs):
        raise RuntimeError("an image uses another camera")
    hold_path = os.path.join(V2_ROOT, "holdout_%s.txt" % fc)
    held = read_list(hold_path)
    if held != floor_holdout(fc, names, read_selection()[fc])[0]:
        raise SystemExit("%s does not match the v2 rule; run 'holdout' first" % rel(hold_path))
    hold = set(held)
    kept_imgs = [im for k, im in enumerate(imgs) if im.name not in hold and k % 1 == 0]   # twin_prep.make, every=1
    kept_names = [im.name for im in kept_imgs]
    img_held = np.array([n in hold for n in names])
    t0 = time.time()
    ex = extract(rec, imgs)
    timing["extract_s"] = time.time() - t0
    t0 = time.time()
    res = clean_points(ex["obs_pid"], ex["obs_row"], ex["obs_xy"], ex["R"], ex["t"], img_held, cam, pids=ex["pids"])
    timing["triangulate_s"] = time.time() - t0
    st = res["status"]
    pids = res["pids"]
    ok = st == ST_KEPT
    if res["n_one_frame_tracks_passing_the_other_filters"]:
        raise AssertionError("a track seen in one frame only passed the depth, error and angle filters")
    ids = subsample_ids(pids[ok])
    if ids.size == 0:
        raise RuntimeError("no point survived")
    wt = np.searchsorted(pids, ids)
    if not np.array_equal(pids[wt], ids) or not ok[wt].all():
        raise AssertionError("subsample picked a non-surviving point")
    X = res["X"][wt]
    if not np.isfinite(X).all():
        raise AssertionError("non-finite written position")
    t0 = time.time()
    pos, owner = kept_obs_of(res, wt)
    k_row = ex["obs_row"][res["kidx"]]
    k_xy = ex["obs_xy"][res["kidx"]]
    rgb, read = frame_colours(os.path.join(ROOT, TP.FRAMES[fc]), names, img_held, k_row[pos], k_xy[pos], owner,
                              ids.size, (int(cam.width), int(cam.height)))
    if set(read) & hold:
        raise AssertionError("a held-out frame was read")
    timing["colour_s"] = time.time() - t0
    t0 = time.time()
    # everything that is written is built and checked in memory first
    if res["checks"]["undistort_roundtrip_max_px"] > 1e-4 or res["checks"]["projection_numpy_vs_pycolmap_max_px"] > 1e-6:
        raise AssertionError("camera model self-check failed: %s" % res["checks"])
    itxt = images_text(kept_imgs)
    texts = {"cameras.txt": cameras_text(cam), "images.txt": itxt,
             "points3D.txt": points3d_text(X, rgb, res["err_mean"][wt])}
    txt_names = [l.split()[-1] for l in itxt.splitlines() if l and not l.startswith("#")]
    no_held_txt = not (set(txt_names) & hold)
    if txt_names != kept_names or not no_held_txt:
        raise AssertionError("images.txt does not list exactly the kept frames")
    n_lines = texts["points3D.txt"].count("\n")
    if n_lines != ids.size + 1:
        raise AssertionError("points3D.txt would have %d lines, expected %d" % (n_lines, ids.size + 1))
    lost = res["n_kept"][wt] < res["n_orig"][wt]
    dpos = np.sqrt(((X - ex["xyz_orig"][wt]) ** 2).sum(axis=1))
    # from here on files are written: a prep.json of an earlier run must not survive next to newer data files
    pj = os.path.join(out, "prep.json")
    if os.path.exists(pj):
        os.remove(pj)
    os.makedirs(sp, exist_ok=True)
    for f, s in texts.items():
        write_text(os.path.join(sp, f), s)
    save_npz_fixed(os.path.join(out, "points_source.npz"), {
        "point3D_id": ids.astype(np.int64), "xyz": X, "rgb": rgb,
        "n_obs_kept": res["n_kept"][wt].astype(np.int32), "n_obs_original": res["n_orig"][wt].astype(np.int32),
        "lost_heldout_element": lost, "err_max_px": res["err_max"][wt], "err_mean_px": res["err_mean"][wt],
        "tri_angle_max_deg": res["ang"][wt], "min_depth": res["min_depth"][wt], "pos_change": dpos,
        "n_img_kept": res["n_img_kept"][wt].astype(np.int32), "n_img_original": res["n_img_orig"][wt].astype(np.int32)})
    timing["write_s"] = time.time() - t0
    t0 = time.time()
    copy_info = (copy_frames(os.path.join(ROOT, TP.FRAMES[fc]), im_dir, kept_names, hold) if copy_images
                 else "not copied (--no-images check folder)")
    timing["copy_images_s"] = time.time() - t0
    # assertions on what was written
    for f, s in texts.items():
        with open(os.path.join(sp, f), encoding="utf-8") as fh:          # universal newlines: CRLF reads as '\n'
            if fh.read() != s:
                raise AssertionError("%s does not read back as built" % f)
    on_disk = sorted(os.listdir(im_dir)) if copy_images else None
    no_held_dir = (not (set(on_disk) & hold)) if copy_images else None
    if copy_images and (on_disk != sorted(kept_names) or not no_held_dir):
        raise AssertionError("images/ does not hold exactly the kept frames")
    # statistics
    lin = res["lin"]
    cand = res["n_kept"] >= MIN_KEPT
    two = res["n_img_kept"] >= 2
    unch = ok & (res["n_kept"] == res["n_orig"])
    unch_w = ~lost
    changed = ok & ~unch
    held_obs = int(img_held[ex["obs_row"]].sum())
    counts = {
        "points_original": int(pids.size), "observations_original": int(ex["obs_pid"].size),
        "observations_in_heldout_frames": held_obs,
        "points_with_a_heldout_element": int((res["n_kept"] < res["n_orig"]).sum()),
        "tracks_lt2_kept_elements": int((~cand).sum()), "tracks_ge2_kept_elements": int(cand.sum()),
        "tracks_ge2_kept_elements_in_one_frame_only": int((cand & ~two).sum()),
        "after_two_distinct_kept_frames": int((cand & two).sum()),
        "after_linear_step_finite": int((cand & two & lin).sum()),
        "after_positive_depth": int(np.isin(st, (ST_ERROR, ST_ANGLE, ST_KEPT)).sum()),
        "after_reprojection_le_2px": int(np.isin(st, (ST_ANGLE, ST_KEPT)).sum()),
        "after_angle_ge_2deg": int(ok.sum()),
        "written": int(ids.size)}
    sel_counts = {STATUS_NAMES[k]: int((st == k).sum()) for k in STATUS_ORDER}
    if sum(sel_counts.values()) != pids.size:
        raise AssertionError("status counts do not add up")
    unchanged_track = res["n_kept"] == res["n_orig"]

    def by_type(m):
        return {"n": int(m.sum()), "status": {STATUS_NAMES[k]: int((st[m] == k).sum()) for k in STATUS_ORDER},
                "share_kept": float((ok & m).sum() / m.sum()) if m.any() else None}
    sep, gsep = duplicate_separation(res, ex["obs_pid"], ex["obs_xy"], ex["obs_row"])
    forced = cand & (sep > 2.0 * ERR_MAX_PX)
    info = {
        "floor": fc, "design": "protocol D33 (Section 17)", "source": TP.SPARSE[fc], "out": rel(out),
        "n_images_source": len(imgs), "n_images_kept": len(kept_imgs), "n_holdout_requested": len(hold),
        "n_holdout_found": int(img_held.sum()), "every": 1, "n_points": int(ids.size),
        "camera": [int(cam.width), int(cam.height)] + [float(v) for v in list(cam.params)[:4]],
        "camera_model_source": "OPENCV " + " ".join("%.17g" % v for v in cam.params),
        "pose_check_median_px": med, "pose_check_n": npc,
        "method": {
            "holdout": rel(hold_path) + " (recomputed from selection.csv, the model names and the frames on disk; "
                                        "equal)",
            "observations": "track elements of the original model; pixel coordinates from the images' points2D; "
                            "both tables equal",
            "undistort": "pycolmap Camera.cam_from_img (OPENCV, iterative)",
            "linear": "homogeneous multi-view DLT (rows x*P3-P1, y*P3-P2; origin at the mean kept camera centre; "
                      "4x4 normal matrix, smallest eigenvector by %d cyclic Jacobi sweeps, numpy)" % JACOBI_SWEEPS,
            "refinement": "Levenberg-Marquardt, Marquardt diagonal damping, lambda0 %g, at most %d iterations, "
                          "pixel reprojection error in the original (distorted) frame with the full OPENCV model; "
                          "only the linear step uses the undistorted coordinates (D33's 'on undistorted "
                          "coordinates' implemented as specified for the build)" % (LM_LAMBDA0, LM_MAX_ITER),
            "filters": "z > 0 in every kept view; pycolmap img_from_cam error <= %.1f px in every kept observation; "
                       "largest pairwise ray angle >= %.1f deg (plain angle); the filters apply to every track, "
                       "also to tracks that never had a held-out element" % (ERR_MAX_PX, MIN_ANGLE_DEG),
            "counting": "kept elements and observations are TRACK ELEMENTS (COLMAP's semantics): two keypoints of "
                        "one track in one frame count twice in the '>= 2 kept elements' rule, n_obs_kept, the mean "
                        "error and the colour mean; a track whose kept elements lie in one frame only is labelled "
                        "fewer_than_2_distinct_kept_images (it is triangulated like every other track and fails "
                        "the depth or angle filter anyway); n_img_kept counts distinct frames",
            "colour": "mean RGB of the kept observations, bilinear at (x-0.5, y-0.5) clamped to the frame, "
                      "rounded half up; frames read once each by cv2 (IMREAD_COLOR | IMREAD_IGNORE_ORIENTATION)",
            "subsample": "numpy default_rng(%d).choice over the sorted surviving original point3D ids, %d points "
                         "(twin_prep.make's rule)" % (SEED, MAX_POINTS)},
        "holdout_file": rel(hold_path),
        "residual_limitations": RESIDUAL_LIMITATIONS,
        "counts": counts, "status_counts": sel_counts,
        "failures_independent_among_finite_linear": res["indep"],
        "folded_angle_would_change_decision": res["folded_angle_changes_decision"],
        "share_written_points_whose_track_lost_a_heldout_element": float(lost.mean()),
        "n_written_points_whose_track_lost_a_heldout_element": int(lost.sum()),
        "n_written_points_with_a_repeated_kept_frame": int((res["n_img_kept"][wt] < res["n_kept"][wt]).sum()),
        "filter_effect_by_track_type": {
            "note": "v2 differs from v1 by the holdout AND by these filters, which also drop tracks that never had "
                    "a held-out element (COLMAP's own defaults are 4 px and 1.5 deg)",
            "tracks_without_a_heldout_element": by_type(unchanged_track),
            "tracks_that_lost_a_heldout_element": by_type(~unchanged_track),
            "share_original_points_surviving": float(ok.mean())},
        "duplicate_keypoints": {
            "note": "kept observations of one track in the same frame; a separation above 2 x %.1f px cannot meet "
                    "the error filter in both" % ERR_MAX_PX,
            "n_track_frame_groups_with_ge2_kept_obs": int(gsep.size), "separation_px": summ(gsep),
            "n_tracks_ge2_with_a_repeated_kept_frame": int((cand & (res["n_img_kept"] < res["n_kept"])).sum()),
            "n_tracks_forced_above_2px_by_separation": int(forced.sum()),
            "n_of_those_without_a_heldout_element": int((forced & unchanged_track).sum()),
            "n_kept_with_separation_above_bound": int((ok & (sep > 2.0 * ERR_MAX_PX)).sum())},
        "stats_written": {"err_max_px": summ(res["err_max"][wt]), "err_mean_px": summ(res["err_mean"][wt]),
                          "tri_angle_max_deg": summ(res["ang"][wt]), "pos_change_sfm": summ(dpos),
                          "pos_change_sfm_track_unchanged": summ(dpos[unch_w]),
                          "pos_change_sfm_track_lost_elements": summ(dpos[lost]),
                          "n_obs_kept": summ(res["n_kept"][wt]), "n_img_kept": summ(res["n_img_kept"][wt]),
                          "min_depth_sfm": summ(res["min_depth"][wt])},
        "stats_surviving": {"n": int(ok.sum()), "err_max_px": summ(res["err_max"][ok]),
                            "tri_angle_max_deg": summ(res["ang"][ok]),
                            "pos_change_sfm": summ(np.sqrt(((res["X"][ok] - ex["xyz_orig"][ok]) ** 2).sum(axis=1))),
                            "n_track_unchanged": int(unch.sum()), "n_track_lost_elements": int(changed.sum())},
        "refinement": {"iterations": summ(res["n_iter"][cand & two & lin]),
                       "n_hit_iteration_cap": int((cand & two & lin & ~res["conv"]).sum()),
                       "n_kept_hit_iteration_cap": int((ok & ~res["conv"]).sum()),
                       "dlt_to_refined_shift_sfm_written": summ(np.sqrt(((res["X0"][wt] - X) ** 2).sum(axis=1)))},
        "validation_against_original_model_unchanged_tracks": {
            "note": "tracks without a held-out element: the clean estimate should reproduce the original point",
            "n_written": int(unch_w.sum()), "pos_change_sfm": summ(dpos[unch_w]),
            "share_pos_change_below_1e-6_sfm": float((dpos[unch_w] < 1e-6).mean()) if unch_w.any() else None,
            "mean_error_minus_original_error_px": summ((res["err_mean"][wt] - ex["err_orig"][wt])[unch_w]),
            "colour_exact_match_share": float((rgb[unch_w] == ex["rgb_orig"][wt][unch_w]).all(axis=1).mean())
            if unch_w.any() else None,
            "colour_mean_abs_diff": float(np.abs(rgb[unch_w].astype(int) - ex["rgb_orig"][wt][unch_w].astype(int)).mean())
            if unch_w.any() else None},
        "colour": {"frames_read": len(read), "observations_sampled": int(pos.size),
                   "frames_read_all_kept": set(read) <= set(kept_names)},
        "selfchecks": dict(res["checks"], track_and_image_observations_equal=True,
                           camera_centre_vs_projection_center_max=ex["centre_check_max"],
                           one_frame_tracks_passing_the_other_filters=res["n_one_frame_tracks_passing_the_other_filters"],
                           files_read_back_as_built=True),
        "no_heldout_name_in_images_txt": bool(no_held_txt), "no_heldout_name_in_images_dir": no_held_dir,
        "images_txt_lists_exactly_the_kept_frames": True,
        "images_dir_holds_exactly_the_kept_frames": (on_disk == sorted(kept_names)) if copy_images else None,
        "images": copy_info,
        "inputs_sha256": {rel(os.path.join(ROOT, TP.SPARSE[fc], f)): sha256_file(os.path.join(ROOT, TP.SPARSE[fc], f))
                          for f in sorted(os.listdir(os.path.join(ROOT, TP.SPARSE[fc])))},
        "outputs_sha256": {f: sha256_file(os.path.join(sp, f)) for f in ("cameras.txt", "images.txt", "points3D.txt")},
        "script": rel(script), "script_sha256": sha256_file(script),
        "twin_prep_sha256": sha256_file(os.path.join(HERE, "twin_prep.py")),
    }
    info["inputs_sha256"][rel(SEL)] = sha256_file(SEL)
    info["inputs_sha256"][rel(hold_path)] = sha256_file(hold_path)
    info["outputs_sha256"]["points_source.npz"] = sha256_file(os.path.join(out, "points_source.npz"))
    timing["total_s"] = time.time() - t_all
    info["timing"] = timing
    write_text(os.path.join(out, "prep.json"), json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("floor", "n_images_kept", "n_holdout_found", "counts",
                                           "share_written_points_whose_track_lost_a_heldout_element",
                                           "timing")}, indent=1))
    return info


# ---------------------------------------------------------------------------------------------------------- verify
DATA_FILES = ("cameras.txt", "images.txt", "points3D.txt", "points_source.npz")


def verify(fc, data_dir=None):
    """Check a data folder against its prep.json (for the queue, before Brush). Writes nothing; SystemExit(1) with a
    JSON list of the problems if anything differs."""
    d = resolve(data_dir) if data_dir else os.path.join(V2_ROOT, "data_%s" % fc)
    sp = os.path.join(d, "sparse", "0")
    pj = os.path.join(d, "prep.json")
    if not os.path.isfile(pj):
        raise SystemExit("verify %s: no prep.json (prep did not finish)" % rel(d))
    with open(pj, encoding="utf-8") as f:
        info = json.load(f)
    problems = []
    me = sha256_file(os.path.abspath(__file__))
    if info.get("floor") != fc:
        problems.append("prep.json is for floor %r" % info.get("floor"))
    if info.get("script_sha256") != me:
        problems.append("prep.json was written by twin_clean.py %s; this file is %s" % (info.get("script_sha256"), me))
    outs = info.get("outputs_sha256", {})
    if sorted(outs) != sorted(DATA_FILES):
        problems.append("prep.json records outputs %s" % sorted(outs))
    for f in DATA_FILES:
        p = os.path.join(d, f) if f.endswith(".npz") else os.path.join(sp, f)
        if not os.path.isfile(p) or sha256_file(p) != outs.get(f):
            problems.append("%s is missing or differs from prep.json" % f)
    for rp, h in sorted(info.get("inputs_sha256", {}).items()):
        p = os.path.join(ROOT, rp)
        if not os.path.isfile(p) or sha256_file(p) != h:
            problems.append("input %s is missing or changed since prep" % rp)
    hold_rel = info.get("holdout_file")
    if not hold_rel or hold_rel not in info.get("inputs_sha256", {}):
        problems.append("prep.json names no hashed holdout file")
        held = set()
    else:
        held = set(read_list(os.path.join(ROOT, hold_rel)))
    names = []
    if os.path.isfile(os.path.join(sp, "images.txt")):
        with open(os.path.join(sp, "images.txt"), encoding="utf-8") as f:
            names = [l.split()[-1] for l in f.read().splitlines() if l.strip() and not l.startswith("#")]
    if not names or names != sorted(set(names)):
        problems.append("images.txt lists no frame, or not sorted and unique")
    if set(names) & held:
        problems.append("images.txt lists held-out frames: %s" % sorted(set(names) & held)[:5])
    if len(names) != info.get("n_images_kept"):
        problems.append("images.txt lists %d frames, prep.json %s" % (len(names), info.get("n_images_kept")))
    img_dir = os.path.join(d, "images")
    copied = isinstance(info.get("images"), dict)
    if copied:
        on_disk = sorted(os.listdir(img_dir)) if os.path.isdir(img_dir) else []
        if on_disk != names:
            problems.append("images/ does not hold exactly the frames of images.txt")
        if set(on_disk) & held:
            problems.append("images/ holds held-out frames: %s" % sorted(set(on_disk) & held)[:5])
        od = set(on_disk)
        lines = ["%s  %s" % (sha256_file(os.path.join(img_dir, n)), n) for n in names if n in od]
        if hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest() != info["images"].get("sha256_of_name_hash_list"):
            problems.append("the frames in images/ do not hash to the list recorded in prep.json")
    out = {"verify": rel(d), "floor": fc, "ok": not problems, "problems": problems, "n_images_txt": len(names),
           "images_checked": copied, "script_sha256": me}
    print(json.dumps(out, indent=1))
    if problems:
        raise SystemExit(1)
    return out


# ----------------------------------------------------------------------------------------------------------- gated
def gated_rows(twin_rows, real_rows):
    real = {}
    for r in real_rows:
        if r["crop_id"] in real:
            raise SystemExit("duplicate crop_id in the real manifest: %s" % r["crop_id"])
        real[r["crop_id"]] = r
    out, seen = [], set()
    for t in twin_rows:
        cid = t["crop_id"]
        if cid in seen:
            raise SystemExit("duplicate crop_id in the twin manifest: %s" % cid)
        seen.add(cid)
        rr = real.get(cid)
        if rr is None:
            raise SystemExit("twin crop %s has no real manifest row" % cid)
        if t["variant"] != rr["variant"] or t["frame"] != rr["frame"]:
            raise SystemExit("twin crop %s: variant or frame differs from the real row" % cid)
        if FLOOR_NAME.get(t["floor_code"]) != rr["floor"]:
            raise SystemExit("twin crop %s: floor %s vs %s" % (cid, t["floor_code"], rr["floor"]))
        if t["gate_pass"] not in ("0", "1"):
            raise SystemExit("twin crop %s: gate_pass %r" % (cid, t["gate_pass"]))
        psnr = float(t["psnr_frame_db"])
        if (psnr >= GATE_DB + 5e-4 and t["gate_pass"] != "1") or (psnr < GATE_DB - 5e-4 and t["gate_pass"] != "0"):
            raise SystemExit("twin crop %s: gate_pass %s contradicts PSNR %s" % (cid, t["gate_pass"], psnr))
        if t["gate_pass"] == "1":
            out.append({"crop_id": cid, "variant": t["variant"], "floor": rr["floor"], "tour": rr["tour"],
                        "column_id": rr["column_id"], "frame": t["frame"], "psnr_frame_db": t["psnr_frame_db"],
                        "crop_path": t["twin_crop_path"], "sha256": t["sha256"]})
    return out


def gated_bytes(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=GATED_COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def cmd_gated(twin_root, out=None, real_manifest=REAL_MAN, root=ROOT):
    tw = resolve(twin_root)
    with open(os.path.join(tw, "twin_manifest.csv"), encoding="utf-8", newline="") as f:
        twin_rows = list(csv.DictReader(f))
    with open(real_manifest, encoding="utf-8", newline="") as f:
        real_rows = list(csv.DictReader(f))
    rows = gated_rows(twin_rows, real_rows)
    for r in rows:
        p = os.path.join(root, r["crop_path"])
        if not os.path.isfile(p) or sha256_file(p) != r["sha256"].lower():
            raise SystemExit("gated twin crop %s is missing or its sha256 differs" % r["crop_path"])
    data = gated_bytes(rows)
    dst = resolve(out) if out else os.path.join(tw, "twin_manifest_gated.csv")
    refuse_v1(dst)
    if os.path.exists(dst):
        with open(dst, "rb") as f:
            if f.read() != data:
                raise SystemExit("%s exists with other content; write to a new path instead" % dst)
        state = "identical file already present"
    else:
        d = os.path.dirname(dst)
        if d:
            os.makedirs(d, exist_ok=True)
        write_bytes(dst, data)
        state = "written"
    info = {"out": dst, "state": state, "n_twin_rows": len(twin_rows), "n_gated": len(rows),
            "sha256": hashlib.sha256(data).hexdigest()}
    print(json.dumps(info))
    return info


# ------------------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="CMP 728 clean twins (v2), protocol D33")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("holdout", help="the exact v2 holdout -> work/out/cmp728/twin_v2/holdout_<fc>.txt, holdout.json")
    p = sub.add_parser("prep", help="the v2 Brush training set -> work/out/cmp728/twin_v2/data_<fc>/")
    p.add_argument("--floor", choices=FLOORS, required=True)
    p.add_argument("--out", help="other output folder (a check copy; needs --no-images outside twin_v2/)")
    p.add_argument("--no-images", action="store_true", help="do not copy the kept frames")
    v = sub.add_parser("verify", help="check a data folder against its prep.json (exit 1 on any difference)")
    v.add_argument("--floor", choices=FLOORS, required=True)
    v.add_argument("--data", help="data folder (default work/out/cmp728/twin_v2/data_<fc>)")
    g = sub.add_parser("gated", help="DIR/twin_manifest_gated.csv from DIR/twin_manifest.csv")
    g.add_argument("--twin-root", required=True)
    g.add_argument("--out", help="output file (default DIR/twin_manifest_gated.csv)")
    a = ap.parse_args(argv)
    if a.cmd == "holdout":
        cmd_holdout()
    elif a.cmd == "prep":
        prep(a.floor, a.out, copy_images=not a.no_images)
    elif a.cmd == "verify":
        verify(a.floor, a.data)
    else:
        cmd_gated(a.twin_root, a.out)


if __name__ == "__main__":
    main()
