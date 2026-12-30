"""test_twin_ablation.py -- CMP 728: tests of twin_ablation.py (ablation v1f, protocol D36). Plain asserts, no test
framework, no image is viewed.

Run: python -B scripts/cmp728/test_twin_ablation.py [--tmp DIR] [--report-dir DIR] [--skip-real]
Covers:
- the imported scripts are the frozen D34 versions; writes are refused in the v1 and v2 twin folders;
- the four filters at FIXED positions on synthetic data, against independent references (a per-observation pycolmap
  loop for depth and error, a per-pair numpy loop for the angle): exact data at the true positions; >= 2 distinct
  images (two keypoints in one frame are not enough, whatever the thresholds); depth and error in a HELD-OUT view
  count in v1f (twin_clean's v2 drops those observations first and keeps the point); inclusive bounds; the position
  is used as given (never re-estimated); the mean error counts track elements; held-out element counts; a
  non-finite position; input validation;
- synthetic consistency with twin_clean: on tracks without a held-out element, the v1f filters at twin_clean's
  re-triangulated positions reproduce twin_clean's measurements bit for bit and its labels exactly;
- the subsample rule (twin_prep.make's lines, re-typed here) and the points3D.txt line format of twin_prep.make;
- 'verify' on synthetic v1f and v2 folders: every tampering is refused;
- the KEY CONSISTENCY CHECK on the real data (both floors): twin_clean's v2 status logic is re-run and must reproduce
  v2's points_source.npz (ids, positions, errors, angles: bit for bit) and v2's prep.json counts; for every original
  track without a held-out element, (a) the v1f filters at v2's positions give v2's label and measurements exactly
  (same observations, same filters), (b) the v1f decision at the ORIGINAL position is compared with v2's decision
  (agreement counts reported; a disagreement needs a position difference), and (c) the original position is compared
  with v2's re-triangulated one at twin_clean's documented tolerance (1e-6 SfM units; v2's recorded share is
  reproduced exactly on its own population). When the v1f data folder exists, its prep.json counts and written set
  are recomputed here too, and 'verify' must pass;
- the disclosure of the D36 contrast v2 - v1f (added after the review of the build): the parts that are not the
  held-out observations, i.e. the independent 600,000-point draws from survivor sets of different sizes and the tracks
  without a held-out element that only v2's re-triangulated position keeps. The survivor-level numbers go into the
  report ('contrast_v2_minus_v1f'); prep.json's fields for v2's written set are recomputed here and must be equal.
Temporary files go to work/out/cmp728/dev/twin_v1f_build/ (or --tmp DIR) and are removed. The consistency reports are
written to work/out/cmp728/dev/twin_v1f_build/consistency_<fc>.json (or --report-dir DIR).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_ablation as TA  # noqa: E402
import twin_clean as TC  # noqa: E402
import twin_prep as TP  # noqa: E402

import pycolmap  # noqa: E402

TMP_PARENT = TA.SCRATCH
REPORT_DIR = TA.SCRATCH
SKIP_REAL = False
REAL_PARAMS = [976.0772588472522, 986.3235067609775, 960.0, 540.0, 0.006619169703509104, -0.002436542335625259,
               0.001766989479658935, 0.0006407304701363892]          # the Kat_1 model's OPENCV camera
MEAS = ("min_depth", "err_max", "err_mean", "ang", "angf")


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def camera(params=REAL_PARAMS):
    return pycolmap.Camera(model="OPENCV", width=1920, height=1080, params=list(params))


def look_at(C, target):
    """cam_from_world (R, t) of a camera at C looking at target; camera rows right, down, forward; world z up."""
    f = np.asarray(target, float) - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ C


def scene(n_cams=12, n_pts=300, radius=6.0, seed=0):
    rng = np.random.default_rng(seed)
    Rs, ts = [], []
    for k in range(n_cams):
        a = np.radians(-40 + 80 * k / (n_cams - 1))
        C = np.array([radius * np.sin(a), -radius * np.cos(a), rng.uniform(-0.3, 0.3)])
        R, t = look_at(C, rng.normal(0, 0.2, 3))
        Rs.append(R)
        ts.append(t)
    X = rng.uniform(-1.0, 1.0, (n_pts, 3))
    return np.array(Rs), np.array(ts), X


def px(cam, R, t, x):
    return np.asarray(cam.img_from_cam((R @ x + t).reshape(1, 3), check_cheirality=False), float)[0]


def observe(cam, R, t, X, keep_prob=1.0, seed=0):
    """Observations (pid, row, xy) of points X in the cameras where they project inside the frame, sorted; with
    keep_prob < 1 each observation is kept at random (at least 2 per point)."""
    rng = np.random.default_rng(seed)
    o_pid, o_row, o_xy = [], [], []
    for j, x in enumerate(X):
        cand = []
        for k in range(len(R)):
            xc = R[k] @ x + t[k]
            if xc[2] <= 0:
                continue
            uv = px(cam, R[k], t[k], x)
            if 0 <= uv[0] < 1920 and 0 <= uv[1] < 1080:
                cand.append((k, uv))
        if keep_prob < 1.0 and len(cand) > 2:
            m = rng.random(len(cand)) < keep_prob
            if m.sum() < 2:
                m[rng.choice(len(cand), 2, replace=False)] = True
            cand = [c for c, mm in zip(cand, m) if mm]
        for k, uv in cand:
            o_pid.append(j + 1)
            o_row.append(k)
            o_xy.append(uv)
    return np.array(o_pid, np.int64), np.array(o_row, np.int64), np.array(o_xy, float)


def ref_measure(cam, R, t, pid, row, xy, pids, X):
    """Independent references: per-observation pycolmap loop (depth, error) and per-pair numpy loop (plain angle)."""
    C = -np.einsum("kji,kj->ki", R, t)
    out = {k: np.full(len(pids), np.nan) for k in ("min_depth", "err_max", "err_mean", "ang")}
    for j, p in enumerate(pids):
        m = np.flatnonzero(pid == p)
        z, e = [], []
        for i in m:
            xc = R[row[i]] @ X[j] + t[row[i]]
            z.append(xc[2])
            e.append(float(np.linalg.norm(px(cam, R[row[i]], t[row[i]], X[j]) - xy[i])))
        a = 0.0
        for i1, i2 in itertools.combinations(m, 2):
            u1, u2 = X[j] - C[row[i1]], X[j] - C[row[i2]]
            c = np.dot(u1, u2) / (np.linalg.norm(u1) * np.linalg.norm(u2))
            a = max(a, float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))))
        out["min_depth"][j], out["err_max"][j], out["err_mean"][j], out["ang"][j] = min(z), max(e), np.mean(e), a
    return out


# --------------------------------------------------------------------------------------------- synthetic tests
def test_frozen_and_guards():
    assert TA.check_frozen() == TA.FROZEN_SHA256
    assert (TA.ERR_MAX_PX, TA.MIN_ANGLE_DEG, TA.MAX_POINTS, TA.SEED) == (2.0, 2.0, 600_000, 20261128)
    for p in (os.path.join(TC.V1_ROOT, "data_1d", "x.txt"), os.path.join(TC.V2_ROOT, "data_1d", "prep.json"),
              os.path.join(TC.OUT, "preds_twin", "x"), os.path.join(TC.V1_ROOT)):
        assert raises(SystemExit, TA.guard_write, p), p
        assert raises(SystemExit, TA.guard_write, p, TA.SCRATCH), p
    TA.guard_write(os.path.join(TA.V1F_ROOT, "data_1d", "prep.json"))
    TA.guard_write(os.path.join(TA.SCRATCH, "compare_1d.json"), TA.SCRATCH)
    assert raises(SystemExit, TA.guard_write, os.path.join(TA.SCRATCH, "x.json"))          # not inside twin_v1f/
    assert not TC.inside(TA.V1F_ROOT, TC.V1_ROOT) and not TC.inside(TA.V1F_ROOT, TC.V2_ROOT)


def test_filters_exact_scene():
    cam = camera()
    R, t, X = scene(seed=21)
    pid, row, xy = observe(cam, R, t, X, keep_prob=0.4, seed=22)
    held = np.zeros(len(R), bool)
    held[[2, 7]] = True
    r = TA.fixed_filters(pid, row, xy, R, t, X, cam, img_held=held)
    pids = r["pids"]
    assert np.array_equal(pids, np.unique(pid))
    ref = ref_measure(cam, R, t, pid, row, xy, pids, X)
    assert np.abs(r["min_depth"] - ref["min_depth"]).max() < 1e-12
    assert np.abs(r["err_max"] - ref["err_max"]).max() < 1e-9 and np.abs(r["err_mean"] - ref["err_mean"]).max() < 1e-9
    assert np.abs(r["ang"] - ref["ang"]).max() < 1e-7, np.abs(r["ang"] - ref["ang"]).max()
    assert r["err_max"].max() < 1e-6                                     # exact observations at the true positions
    n_obs = np.array([(pid == p).sum() for p in pids])
    n_img = np.array([len(set(row[pid == p].tolist())) for p in pids])
    n_oh = np.array([((pid == p) & held[row]).sum() for p in pids])
    assert np.array_equal(r["n_obs"], n_obs) and np.array_equal(r["n_img"], n_img)
    assert np.array_equal(r["n_obs_held"], n_oh) and np.array_equal(r["n_img_held"], n_oh)
    assert 0 < (n_oh > 0).sum() < len(pids)                              # both track types occur
    want = np.where(n_img < 2, TA.V_ONE_IMAGE, np.where(ref["ang"] >= 2.0, TA.V_KEPT, TA.V_ANGLE))
    assert np.array_equal(r["status"], want)
    assert (r["status"] == TA.V_KEPT).sum() > 200
    c = TA.counts_through_filters(r)
    assert c["points_original"] == len(pids) and c["after_angle_ge_2deg"] == int((want == TA.V_KEPT).sum())
    assert sum(TA.status_counts(r["status"]).values()) == len(pids)
    # batch independence: one track alone gives bit-identical values
    j = 17
    m = pid == pids[j]
    rj = TA.fixed_filters(pid[m], row[m], xy[m], R, t, X[j:j + 1], cam)
    assert all(np.array_equal(rj[k][0], r[k][j]) for k in MEAS)
    # input validation
    assert raises(ValueError, TA.fixed_filters, pid[::-1], row[::-1], xy[::-1], R, t, X, cam)
    assert raises(ValueError, TA.fixed_filters, pid, row, xy, R, t, X[:-1], cam)
    assert raises(ValueError, TA.fixed_filters, pid, row, xy, R, t, X, cam, pids=pids[1:])
    assert raises(ValueError, TA.fixed_filters, pid, row, xy, R, t, X, cam, img_held=held[:-1])
    assert raises(ValueError, TC.camera_params, pycolmap.Camera(model="PINHOLE", width=10, height=10, params=[1, 1, 5, 5]))


def test_error_and_depth_in_heldout_views_count():
    cam = camera()
    R, t, X = scene(n_cams=4, n_pts=1, seed=8)
    pid, row, xy = observe(cam, R, t, X)
    assert row.tolist() == [0, 1, 2, 3]
    held = np.array([False, False, False, True])
    r = TA.fixed_filters(pid, row, xy, R, t, X, cam, img_held=held)
    assert r["status"][0] == TA.V_KEPT and r["n_obs_held"][0] == 1
    # the held-out observation moved by 10 px: v1f judges every observation -> dropped
    xy2 = xy.copy()
    xy2[3, 0] += 10.0
    r2 = TA.fixed_filters(pid, row, xy2, R, t, X, cam, img_held=held)
    assert r2["status"][0] == TA.V_ERROR and abs(r2["err_max"][0] - 10.0) < 0.05, r2["err_max"][0]
    assert abs(r2["err_mean"][0] - r2["err_max"][0] / 4) < 1e-9          # mean over all four elements
    # ... while v2 (twin_clean) drops the held-out observation first and keeps the point
    v2 = TC.clean_points(pid, row, xy2, R, t, held, cam)
    assert v2["status"][0] == TC.ST_KEPT and v2["err_max"][0] < 1e-6
    # the bound is inclusive; with every view kept twin_clean drops it too
    assert TA.fixed_filters(pid, row, xy2, R, t, X, cam, err_max_px=float(r2["err_max"][0]))["status"][0] == TA.V_KEPT
    assert TC.clean_points(pid, row, xy2, R, t, np.zeros(4, bool), cam)["status"][0] == TC.ST_ERROR
    # the position is used as given: a shifted position raises the error; nothing is re-estimated
    Xs = X + np.array([0.02, -0.015, 0.01])
    r3 = TA.fixed_filters(pid, row, xy, R, t, Xs, cam)
    ref = ref_measure(cam, R, t, pid, row, xy, [1], Xs)
    assert r3["err_max"][0] > 1.0 and abs(r3["err_max"][0] - ref["err_max"][0]) < 1e-9, r3["err_max"][0]
    assert abs(r3["err_mean"][0] - ref["err_mean"][0]) < 1e-9
    # depth in a held-out view: a point in front of A and B, behind C (held out; C looks away from it)
    RA, tA = look_at(np.array([0.0, -6.0, 0.0]), np.zeros(3))
    RB, tB = look_at(np.array([0.8, -6.0, 0.0]), np.zeros(3))
    RC, tC = look_at(np.array([0.0, 6.0, 0.0]), np.array([0.0, 12.0, 0.0]))
    R3, t3 = np.array([RA, RB, RC]), np.array([tA, tB, tC])
    x = np.array([0.05, 0.0, 0.03])
    assert (RC @ x + tC)[2] < 0
    xy3 = np.array([px(cam, R3[k], t3[k], x) for k in range(3)])
    held3 = np.array([False, False, True])
    r4 = TA.fixed_filters(np.array([5, 5, 5]), np.array([0, 1, 2]), xy3, R3, t3, x[None], cam, img_held=held3)
    assert r4["status"][0] == TA.V_DEPTH and r4["min_depth"][0] < 0
    assert TC.clean_points(np.array([5, 5, 5]), np.array([0, 1, 2]), xy3, R3, t3, held3, cam)["status"][0] == TC.ST_KEPT
    # depth is checked before the error: also with a huge error bound
    assert TA.fixed_filters(np.array([5, 5, 5]), np.array([0, 1, 2]), xy3, R3, t3, x[None], cam,
                            err_max_px=1e9)["status"][0] == TA.V_DEPTH


def test_angle_one_image_and_not_finite():
    cam = camera()
    target = np.zeros(3)
    for base, want in ((0.10, TA.V_ANGLE), (0.32, TA.V_KEPT)):           # about 0.95 deg and 3 deg at 6 m
        Rs, ts = zip(*[look_at(np.array([x, -6.0, 0.0]), target) for x in (-base / 2, base / 2)])
        R, t = np.array(Rs), np.array(ts)
        X = np.array([[0.05, 0.1, 0.02]])
        pid, row, xy = observe(cam, R, t, X)
        r = TA.fixed_filters(pid, row, xy, R, t, X, cam)
        assert r["status"][0] == want, (base, r["ang"][0])
        C = TC.centres(R, t)
        ang_ref = np.degrees(pycolmap.calculate_triangulation_angle(C[0], C[1], X[0]))
        assert abs(r["ang"][0] - ang_ref) < 1e-6 and abs(r["angf"][0] - ang_ref) < 1e-6
        # inclusive at the bound
        assert TA.fixed_filters(pid, row, xy, R, t, X, cam, min_angle_deg=float(r["ang"][0]))["status"][0] == TA.V_KEPT
    # a wide pair: plain angle above 90 deg, the folded angle is its supplement (reported, not used)
    RA, tA = look_at(np.array([-3.0, -0.5, 0.0]), np.zeros(3))
    RB, tB = look_at(np.array([3.0, -0.5, 0.0]), np.zeros(3))
    R, t = np.array([RA, RB]), np.array([tA, tB])
    x = np.array([0.0, 0.0, 0.0])
    xy = np.array([px(cam, R[k], t[k], x) for k in range(2)])
    r = TA.fixed_filters(np.array([1, 1]), np.array([0, 1]), xy, R, t, x[None], cam)
    assert r["ang"][0] > 90 and abs(r["angf"][0] - (180 - r["ang"][0])) < 1e-9 and r["status"][0] == TA.V_KEPT
    # two keypoints of one track in ONE frame: fewer than 2 distinct images, whatever the thresholds
    R1, t1 = R[:1], t[:1]
    xy1 = np.array([px(cam, R1[0], t1[0], x), px(cam, R1[0], t1[0], x) + [1.5, 0.0]])
    r = TA.fixed_filters(np.array([3, 3]), np.array([0, 0]), xy1, R1, t1, x[None], cam, err_max_px=1e9,
                         min_angle_deg=0.0)
    assert r["status"][0] == TA.V_ONE_IMAGE and r["n_obs"][0] == 2 and r["n_img"][0] == 1
    assert r["n_one_image_tracks_passing_the_other_filters"] == 1        # prep() asserts 0 for the registered bounds
    assert abs(r["err_mean"][0] - 0.75) < 1e-9 and abs(r["err_max"][0] - 1.5) < 1e-9   # track elements count
    r = TA.fixed_filters(np.array([3, 3]), np.array([0, 0]), xy1, R1, t1, x[None], cam)
    assert r["status"][0] == TA.V_ONE_IMAGE and r["ang"][0] < 1e-5 and r["n_one_image_tracks_passing_the_other_filters"] == 0
    # a repeated frame inside a two-image track: n_obs 3, n_img 2, mean over 3 elements
    xy2 = np.array([px(cam, R[0], t[0], x), px(cam, R[0], t[0], x) + [0.9, 0.0], px(cam, R[1], t[1], x)])
    r = TA.fixed_filters(np.array([4, 4, 4]), np.array([0, 0, 1]), xy2, R, t, x[None], cam)
    assert r["n_obs"][0] == 3 and r["n_img"][0] == 2 and abs(r["err_mean"][0] - 0.3) < 1e-9 and r["status"][0] == TA.V_KEPT
    # a non-finite position
    r = TA.fixed_filters(np.array([1, 1]), np.array([0, 1]), xy, R, t, np.array([[np.nan, 0.0, 0.0]]), cam)
    assert r["status"][0] == TA.V_NOT_FINITE and r["n_not_finite"] == 1
    assert sorted(TA.V_ORDER) == sorted(TA.V_NAMES)
    assert set(TA.FROM_V2) == set(TC.STATUS_NAMES)


def test_synthetic_consistency_with_twin_clean():
    """On tracks without a held-out element the v1f filters at twin_clean's positions are twin_clean's filters."""
    cam = camera()
    R, t, X = scene(seed=31)
    pid, row, xy = observe(cam, R, t, X, keep_prob=0.35, seed=32)
    rng = np.random.default_rng(33)
    xy = xy + rng.normal(0, 0.6, xy.shape)
    xy[rng.random(len(xy)) < 0.03] += 6.0                                # some outliers for the error filter
    held = np.zeros(len(R), bool)
    held[[3, 8]] = True
    v2 = TC.clean_points(pid, row, xy, R, t, held, cam)
    unch = v2["n_kept"] == v2["n_orig"]
    assert 50 < unch.sum() < len(unch)
    f = TA.fixed_filters(pid, row, xy, R, t, v2["X"], cam, img_held=held)
    assert np.array_equal(f["n_obs_held"] == 0, unch)
    for k in MEAS:
        assert np.array_equal(f[k][unch], v2[k][unch], equal_nan=True), k
    lab = np.array([TA.FROM_V2[int(s)] for s in v2["status"]])
    assert np.array_equal(f["status"][unch], lab[unch])
    labs = set(lab[unch].tolist())
    assert TA.V_KEPT in labs and TA.V_ERROR in labs, labs                 # the comparison is not vacuous
    # tracks with a held-out element: v1f judges them on all observations at the given position, v2 does not
    with_h = ~unch & (v2["status"] != TC.ST_LT2)
    assert with_h.sum() > 10
    assert not all(np.array_equal(f[k][with_h], v2[k][with_h], equal_nan=True) for k in ("err_max", "ang"))
    # with no held-out view every track is unchanged and the labels agree everywhere
    v2b = TC.clean_points(pid, row, xy, R, t, np.zeros(len(R), bool), cam)
    fb = TA.fixed_filters(pid, row, xy, R, t, v2b["X"], cam)
    assert np.array_equal(fb["status"], np.array([TA.FROM_V2[int(s)] for s in v2b["status"]]))


def test_subsample_rule_and_format():
    # twin_prep.make's lines, re-typed: ids sorted; np.sort(default_rng(seed).choice(ids, max_points, replace=False))
    keys = np.random.default_rng(9).permutation(np.arange(5, 3005))
    ids = np.array(sorted(keys.tolist()))
    rng = np.random.default_rng(20261128)
    ref = np.sort(rng.choice(ids, 1000, replace=False))
    assert np.array_equal(TC.subsample_ids(keys, 1000, 20261128), ref)
    assert np.array_equal(TC.subsample_ids(keys[:50], 1000, 20261128), np.sort(keys[:50]))
    assert np.array_equal(TC.subsample_ids(keys, 1000), ref) and TC.MAX_POINTS == 600_000 and TC.SEED == 20261128
    # the rule depends on the surviving set only (not on its order)
    assert np.array_equal(TC.subsample_ids(keys[::-1], 1000, 20261128), ref)
    # points3D.txt: twin_prep.make's line format, numbered from 1
    xyz = np.array([[1.0000004, -2.5, 3.25], [0.1234567, 7.0, -0.0000004]])
    rgb = np.array([[1, 2, 3], [250, 0, 9]], np.uint8)
    err = np.array([0.123456, 1.99995])
    txt = TC.points3d_text(xyz, rgb, err)
    want = "# 3D point list\n" + "".join("%d %.6f %.6f %.6f %d %d %d %.4f\n" % (k, *p, *c, e)
                                         for k, (p, c, e) in enumerate(zip(xyz.tolist(), rgb.tolist(), err.tolist()), 1))
    assert txt == want, txt


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode())


def test_verify_synthetic():
    tmp = tempfile.mkdtemp(dir=TMP_PARENT)
    try:
        r2, r1 = os.path.join(tmp, "twin_v2_x"), os.path.join(tmp, "twin_v1f_x")
        d2, d1 = os.path.join(r2, "data_1d"), os.path.join(r1, "data_1d")
        names = ["Kat_1d_0001_t0000.00s.jpg", "Kat_1d_0002_t0000.33s.jpg"]
        hold = os.path.join(r2, "holdout_1d.txt")
        _write(hold, "Kat_1d_0003_t0000.67s.jpg\n")
        texts = {"cameras.txt": "# Camera list\r\n1 PINHOLE 1920 1080 1 1 960 540\r\n",
                 "images.txt": "# Image list\r\n" + "".join("%d 1 0 0 0 0 0 0 1 %s\r\n\r\n" % (k, n)
                                                             for k, n in enumerate(names, 1))}
        frames = {n: ("frame bytes %d" % k).encode() for k, n in enumerate(names)}
        for d in (d2, d1):
            for f, s in texts.items():
                _write(os.path.join(d, "sparse", "0", f), s)
            for n, b in frames.items():
                _write(os.path.join(d, "images", n), b)
        src = {"point3D_id": np.array([4, 9, 12], np.int64), "xyz": np.array([[0.1, 0.2, 0.3], [1, 2, 3], [-1, 0, 5.5]]),
               "rgb": np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], np.uint8), "err_mean_px": np.array([0.1, 0.25, 1.5])}
        TC.save_npz_fixed(os.path.join(d1, "points_source.npz"), src)
        p3 = TC.points3d_text(src["xyz"], src["rgb"], src["err_mean_px"])
        _write(os.path.join(d1, "sparse", "0", "points3D.txt"), p3.replace("\n", "\r\n"))
        hcopy = os.path.join(r1, "holdout_1d.txt")
        shutil.copyfile(hold, hcopy)
        lines = ["%s  %s" % (hashlib.sha256(frames[n]).hexdigest(), n) for n in names]

        def outs():
            return {f: TC.sha256_file(os.path.join(d1, f) if f.endswith(".npz") else os.path.join(d1, "sparse", "0", f))
                    for f in TA.DATA_FILES}
        info = {"floor": "1d", "script_sha256": TC.sha256_file(os.path.abspath(TA.__file__)),
                "imported_sha256": TA.check_frozen(), "v2_data": TC.rel(d2), "n_images_kept": 2, "n_points": 3,
                "holdout_file": TC.rel(hold), "inputs_sha256": {TC.rel(hold): TC.sha256_file(hold)},
                "holdout_copy": {"file": TC.rel(hcopy), "sha256": TC.sha256_file(hcopy)},
                "outputs_sha256": outs(), "images": {"sha256_of_name_hash_list": TA.name_hash_digest(lines)}}
        pj = os.path.join(d1, "prep.json")
        _write(pj, json.dumps(info))

        def ok():
            return quiet(TA.verify, "1d", d1, d2, check_v2=False)["ok"]

        def refused():
            return raises(SystemExit, quiet, TA.verify, "1d", d1, d2, check_v2=False)
        assert ok()
        assert raises(SystemExit, quiet, TA.verify, "2d", d1, d2, check_v2=False)          # another floor
        # cameras.txt of v2 differs (v1f matches its own prep.json): byte identity with v2 is required
        c2 = os.path.join(d2, "sparse", "0", "cameras.txt")
        _write(c2, texts["cameras.txt"].replace("960 540", "961 540"))
        assert refused()
        _write(c2, texts["cameras.txt"].replace("\r\n", "\n"))                              # same text, other bytes
        assert refused()
        _write(c2, texts["cameras.txt"])
        assert ok()
        # a v1f frame differs from the v2 copy (and from the record)
        f1 = os.path.join(d1, "images", names[1])
        _write(f1, b"other bytes")
        assert refused()
        _write(f1, frames[names[1]])
        # a v2 frame differs: the per-file comparison with v2 catches it
        _write(os.path.join(d2, "images", names[0]), b"v2 changed")
        assert refused()
        _write(os.path.join(d2, "images", names[0]), frames[names[0]])
        assert ok()
        # an extra file in the v2 images/ only
        _write(os.path.join(d2, "images", "Kat_1d_0009_t0003.00s.jpg"), b"x")
        assert refused()
        os.remove(os.path.join(d2, "images", "Kat_1d_0009_t0003.00s.jpg"))
        # a held-out frame in images/ (both folders, so only the holdout rule catches it ... and images.txt)
        for d in (d1, d2):
            _write(os.path.join(d, "images", "Kat_1d_0003_t0000.67s.jpg"), b"held")
        assert refused()
        for d in (d1, d2):
            os.remove(os.path.join(d, "images", "Kat_1d_0003_t0000.67s.jpg"))
        assert ok()
        # points3D.txt tampered
        p3p = os.path.join(d1, "sparse", "0", "points3D.txt")
        _write(p3p, p3.replace("\n", "\r\n") + "4 1 1 1 1 1 1 0.1\r\n")
        assert refused()
        # ... and re-recorded in prep.json: the rebuild from points_source.npz still catches it
        info["outputs_sha256"] = outs()
        _write(pj, json.dumps(info))
        assert refused()
        _write(p3p, p3.replace("\n", "\r\n"))
        info["outputs_sha256"] = outs()
        _write(pj, json.dumps(info))
        assert ok()
        # the holdout copy differs from the v2 holdout file
        _write(hcopy, "Kat_1d_0002_t0000.33s.jpg\n")
        assert refused()
        shutil.copyfile(hold, hcopy)
        assert ok()
        # the v2 holdout changed since prep (an input)
        _write(hold, "Kat_1d_0002_t0000.33s.jpg\n")
        assert refused()
        _write(hold, "Kat_1d_0003_t0000.67s.jpg\n")
        assert ok()
        # prep.json written by another script version / names another v2 folder / missing
        for k, v in (("script_sha256", "0" * 64), ("v2_data", "work/out/cmp728/twin_v2/data_1d"),
                     ("imported_sha256", {"twin_clean.py": "x"})):
            bad = dict(info, **{k: v})
            _write(pj, json.dumps(bad))
            assert refused(), k
        _write(pj, json.dumps(info))
        assert ok()
        os.remove(pj)
        assert refused()
    finally:
        shutil.rmtree(tmp)


# ----------------------------------------------------------------------------------------- the real-data check
def consistency_real(fc):
    t0 = time.time()
    d2 = os.path.join(TC.V2_ROOT, "data_%s" % fc)
    with open(os.path.join(d2, "prep.json"), encoding="utf-8") as f:
        v2_info = json.load(f)
    v2_src = TA.load_npz(os.path.join(d2, "points_source.npz"))
    rec = TP.load(fc)
    cam = next(iter(rec.cameras.values()))
    imgs = sorted(rec.images.values(), key=lambda i: i.name)
    names = [im.name for im in imgs]
    hold = set(TC.read_list(os.path.join(TC.V2_ROOT, "holdout_%s.txt" % fc)))
    img_held = np.array([n in hold for n in names])
    ex = TC.extract(rec, imgs)
    obs = (ex["obs_pid"], ex["obs_row"], ex["obs_xy"], ex["R"], ex["t"])
    # twin_clean's v2 status logic, re-run exactly as twin_clean.prep runs it
    v2 = TC.clean_points(*obs[:3], ex["R"], ex["t"], img_held, cam, pids=ex["pids"])
    pids = v2["pids"]
    st2 = v2["status"]
    ok2 = st2 == TC.ST_KEPT
    ids2 = TC.subsample_ids(pids[ok2])
    wt2 = np.searchsorted(pids, ids2)
    # (1) the re-run IS v2: written ids, positions, errors and angles bit for bit; prep.json counts exactly
    assert np.array_equal(ids2, v2_src["point3D_id"])
    assert np.array_equal(v2["X"][wt2], v2_src["xyz"])
    for k, kk in (("err_max", "err_max_px"), ("err_mean", "err_mean_px"), ("ang", "tri_angle_max_deg"),
                  ("min_depth", "min_depth")):
        assert np.array_equal(v2[k][wt2], v2_src[kk]), k
    unch = v2["n_kept"] == v2["n_orig"]                                  # tracks without a held-out element
    assert np.array_equal(~unch[wt2], v2_src["lost_heldout_element"])
    byt = v2_info["filter_effect_by_track_type"]["tracks_without_a_heldout_element"]
    assert byt["n"] == int(unch.sum())
    assert byt["status"] == {TC.STATUS_NAMES[k]: int((st2[unch] == k).sum()) for k in TC.STATUS_ORDER}
    assert v2_info["status_counts"] == {TC.STATUS_NAMES[k]: int((st2 == k).sum()) for k in TC.STATUS_ORDER}
    # (2) the v1f filters at v2's positions on the unchanged tracks: v2's labels and measurements exactly
    f2 = TA.fixed_filters(*obs, v2["X"], cam, pids=pids, img_held=img_held)
    lab2 = np.array([TA.FROM_V2[int(s)] for s in range(7)], np.int8)[st2]
    assert np.array_equal(f2["n_obs_held"] == 0, unch)
    assert np.array_equal(f2["status"][unch], lab2[unch])
    for k in MEAS:
        assert np.array_equal(f2[k][unch], v2[k][unch], equal_nan=True), k
    # (3) the v1f decision at the ORIGINAL positions vs v2's decision, unchanged tracks
    f1 = TA.fixed_filters(*obs, ex["xyz_orig"], cam, pids=pids, img_held=img_held)
    assert np.array_equal(f1["n_obs_held"] == 0, unch)
    k1 = f1["status"] == TA.V_KEPT
    u = unch
    dX = np.sqrt(((v2["X"] - ex["xyz_orig"]) ** 2).sum(axis=1))
    within = dX < TA.POS_TOL_SFM
    dis = u & (k1 != ok2)
    lab_dis = u & (f1["status"] != lab2)
    assert not (dX[lab_dis] == 0).any()                  # a different decision needs a different position
    # the keep decision agrees wherever the original position agrees with v2's within the documented tolerance
    assert not (dis & within).any(), int((dis & within).sum())
    # (c) the documented tolerance: v2's recorded share on its own population (written points, unchanged tracks)
    wu = ~v2_src["lost_heldout_element"]
    share_w = float((dX[wt2][wu] < 1e-6).mean())
    assert share_w == v2_info["validation_against_original_model_unchanged_tracks"]["share_pos_change_below_1e-6_sfm"]
    agree = int((u & (k1 == ok2)).sum())
    assert agree / u.sum() >= 0.999, agree / u.sum()     # sanity: decisions can differ only where positions differ
    rep = {
        "floor": fc,
        "v2_rerun_reproduces_points_source_and_prep_json": True,
        "v1f_filters_at_v2_positions_equal_v2_on_unchanged_tracks": {"labels": True, "measurements_bit_for_bit": True},
        "unchanged_tracks": int(u.sum()),
        "decision_agreement": {
            "both_keep": int((u & k1 & ok2).sum()), "both_drop": int((u & ~k1 & ~ok2).sum()),
            "v1f_keeps_v2_drops": int((u & k1 & ~ok2).sum()), "v1f_drops_v2_keeps": int((u & ~k1 & ok2).sum()),
            "agree": agree, "share_agree": agree / float(u.sum()),
            "label_agree": int((u & (f1["status"] == lab2)).sum())},
        "v2_labels_unchanged": {TA.V_NAMES[k]: int((lab2[u] == k).sum()) for k in TA.V_ORDER},
        "v1f_labels_unchanged": {TA.V_NAMES[k]: int((f1["status"][u] == k).sum()) for k in TA.V_ORDER},
        "position_agreement_tol_1e-6_sfm": {
            "all_unchanged": {"n": int(u.sum()), "within": int((u & within).sum()),
                              "share": float(within[u].mean()), "max_sfm": float(dX[u].max()),
                              "median_sfm": float(np.median(dX[u]))},
            "unchanged_kept_by_both": {"n": int((u & k1 & ok2).sum()), "within": int((u & k1 & ok2 & within).sum())},
            "v2_written_unchanged_twin_clean_population": {"n": int(wu.sum()), "within": int((dX[wt2][wu] < 1e-6).sum()),
                                                          "share": share_w, "equals_v2_prep_json": True}},
        "disagreements": {
            "n": int(dis.sum()), "n_position_outside_tol": int((dis & ~within).sum()),
            "n_position_within_tol": int((dis & within).sum()),
            "n_label_disagreements": int(lab_dis.sum()), "n_label_disagreements_within_tol": int((lab_dis & within).sum()),
            "rows": [{"point3D_id": int(pids[i]), "pos_diff_sfm": float(dX[i]),
                      "v1f": TA.V_NAMES[int(f1["status"][i])], "v2": TA.V_NAMES[int(lab2[i])],
                      "err_max_v1f": float(f1["err_max"][i]), "err_max_v2": float(v2["err_max"][i]),
                      "ang_v1f": float(f1["ang"][i]), "ang_v2": float(v2["ang"][i])}
                     for i in np.flatnonzero(dis)[:200]]},
        "tracks_with_a_heldout_element": {
            "n": int((~u).sum()), "v1f_keeps": int((~u & k1).sum()), "v2_keeps": int((~u & ok2).sum()),
            "both_keep": int((~u & k1 & ok2).sum())},
    }
    # (5) the D36 contrast v2 - v1f: the parts that are not the held-out observations (disclosed after the review)
    s1, s2 = pids[k1], pids[ok2]
    ids1 = TC.subsample_ids(s1)
    wt1 = np.searchsorted(pids, ids1)
    both = np.intersect1d(s1, s2)
    common = np.intersect1d(ids1, ids2)
    w2_in_s1, w1_in_s2 = np.isin(ids2, s1), np.isin(ids1, s2)
    h2, h1 = ~unch[wt2], ~unch[wt1]
    v2_only_u = u & ok2 & ~k1
    assert not (u & k1 & ~ok2).any()                     # v1f never keeps an unchanged track that v2 drops ...
    assert not (~w1_in_s2 & ~h1).any()                   # ... so every v1f point v2 drops had a held-out element
    c5 = {
        "note": "D36 reads v2 - v1f as the effect of the held-out observations alone. Two parts are not: the "
                "registered rule draws 600,000 points from survivor sets of different sizes, so the two draws are "
                "effectively independent; and tracks without a held-out element can differ by the position alone "
                "(same observations, same filters; v1f judges COLMAP's original position, v2 its re-triangulated one; "
                "'unchanged_tracks_v2_keeps_v1f_drops_v1f_status' names the check v1f fails)",
        "survivors": {"v1f": int(s1.size), "v2": int(s2.size), "both": int(both.size)},
        "written_common": int(common.size),
        "expected_common_if_draws_independent": float(both.size * (ids1.size / s1.size) * (ids2.size / s2.size)),
        "expected_common_given_v2_draw": float(w2_in_s1.sum() * ids1.size / s1.size),
        "v2_written": {"in_v1f_written": int(common.size),
                       "passes_v1f_filters_not_drawn": int(w2_in_s1.sum() - common.size),
                       "dropped_by_v1f_filters_with_a_heldout_element": int((~w2_in_s1 & h2).sum()),
                       "dropped_by_v1f_filters_without_a_heldout_element": int((~w2_in_s1 & ~h2).sum())},
        "v1f_written": {"in_v2_written": int(common.size),
                        "passes_v2_filters_not_drawn": int(w1_in_s2.sum() - common.size),
                        "dropped_by_v2_filters_with_a_heldout_element": int((~w1_in_s2 & h1).sum()),
                        "dropped_by_v2_filters_without_a_heldout_element": int((~w1_in_s2 & ~h1).sum())},
        "unchanged_tracks_v2_keeps_v1f_drops": int(v2_only_u.sum()),
        "unchanged_tracks_v2_keeps_v1f_drops_v1f_status": TA.status_counts(f1["status"], v2_only_u),
        "unchanged_tracks_v2_keeps_v1f_drops_in_v2_written": int(np.isin(pids[v2_only_u], ids2).sum())}
    assert c5["v2_written"]["dropped_by_v1f_filters_without_a_heldout_element"] == \
        c5["unchanged_tracks_v2_keeps_v1f_drops_in_v2_written"]
    assert c5["unchanged_tracks_v2_keeps_v1f_drops"] == rep["decision_agreement"]["v1f_drops_v2_keeps"]
    rep["contrast_v2_minus_v1f"] = c5
    # (4) the v1f data folder, if prep ran: its counts and written set are these
    pj = os.path.join(TA.V1F_ROOT, "data_%s" % fc, "prep.json")
    if os.path.exists(pj):
        with open(pj, encoding="utf-8") as f:
            info = json.load(f)
        src = TA.load_npz(os.path.join(TA.V1F_ROOT, "data_%s" % fc, "points_source.npz"))
        assert np.array_equal(src["point3D_id"], ids1)
        assert np.array_equal(src["xyz"], ex["xyz_orig"][wt1]) and np.array_equal(src["rgb"], ex["rgb_orig"][wt1])
        assert np.array_equal(src["err_mean_px"], f1["err_mean"][wt1]) and np.array_equal(src["err_max_px"], f1["err_max"][wt1])
        assert np.array_equal(src["had_heldout_element"], ~unch[wt1])
        c = TA.counts_through_filters(f1)
        assert all(info["counts"][k] == v for k, v in c.items()), (info["counts"], c)
        assert info["status_counts"] == TA.status_counts(f1["status"])
        assert info["comparison_with_v2_written_set"]["n_common"] == int(np.intersect1d(ids1, ids2).size)
        # prep.json's disclosure fields for v2's written set equal the recomputation above
        cmp = info["comparison_with_v2_written_set"]
        assert cmp["n_v2_written_passing_the_v1f_filters"] == int(w2_in_s1.sum())
        assert cmp["n_v2_written_passing_the_v1f_filters_not_drawn"] == c5["v2_written"]["passes_v1f_filters_not_drawn"]
        assert cmp["n_v2_written_dropped_by_the_v1f_filters"] == {
            "with_a_heldout_element": c5["v2_written"]["dropped_by_v1f_filters_with_a_heldout_element"],
            "without_a_heldout_element": c5["v2_written"]["dropped_by_v1f_filters_without_a_heldout_element"]}
        assert cmp["v1f_status_of_v2_written_dropped_without_a_heldout_element"] == \
            TA.status_counts(f1["status"][wt2], ~w2_in_s1 & ~h2)
        assert abs(cmp["expected_n_common_if_the_v1f_draw_were_independent_of_v2"]
                   - c5["expected_common_given_v2_draw"]) < 1e-9
        assert cmp["contrast_disclosure"] == TA.CONTRAST_NOTE
        assert quiet(TA.verify, fc)["ok"]
        rep["v1f_data_folder"] = {"prep_json_counts_reproduced": True, "written_set_reproduced": True, "verify_ok": True,
                                  "n_written": int(ids1.size), "n_common_with_v2_written": int(np.intersect1d(ids1, ids2).size)}
    rep["timing_s"] = time.time() - t0
    os.makedirs(REPORT_DIR, exist_ok=True)
    TA.write_text(os.path.join(REPORT_DIR, "consistency_%s.json" % fc), json.dumps(rep, indent=1), REPORT_DIR)
    print("  %s: unchanged tracks %d, decisions agree %d (%.6f), v1f keeps/v2 drops %d, v1f drops/v2 keeps %d, "
          "positions within 1e-6 %d (%.6f), disagreements with position outside tol %d"
          % (fc, rep["unchanged_tracks"], agree, rep["decision_agreement"]["share_agree"],
             rep["decision_agreement"]["v1f_keeps_v2_drops"], rep["decision_agreement"]["v1f_drops_v2_keeps"],
             rep["position_agreement_tol_1e-6_sfm"]["all_unchanged"]["within"],
             rep["position_agreement_tol_1e-6_sfm"]["all_unchanged"]["share"],
             rep["disagreements"]["n_position_outside_tol"]))
    return rep


def test_real_consistency():
    if SKIP_REAL:
        print("  (--skip-real: skipped)")
        return
    for fc in TC.FLOORS:
        if not os.path.exists(os.path.join(TC.V2_ROOT, "data_%s" % fc, "prep.json")):
            print("  (v2 data_%s absent: skipped)" % fc)
            continue
        consistency_real(fc)


def main():
    global TMP_PARENT, SKIP_REAL, REPORT_DIR
    if "--tmp" in sys.argv:
        TMP_PARENT = os.path.abspath(sys.argv[sys.argv.index("--tmp") + 1])
    if "--report-dir" in sys.argv:
        REPORT_DIR = os.path.abspath(sys.argv[sys.argv.index("--report-dir") + 1])
    SKIP_REAL = "--skip-real" in sys.argv
    os.makedirs(TMP_PARENT, exist_ok=True)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        t0 = time.time()
        fn()
        print("ok  %-50s %.1f s" % (fn.__name__, time.time() - t0))
    print("all %d tests passed" % len(tests))


if __name__ == "__main__":
    main()
