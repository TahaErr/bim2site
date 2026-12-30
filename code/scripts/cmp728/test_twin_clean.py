"""test_twin_clean.py -- CMP 728: tests of twin_clean.py (plain asserts, no test framework, no image is viewed).

Run: python -B scripts/cmp728/test_twin_clean.py
Covers: integer-hundredths parsing and the inclusive 1.00 s edge (the 2048.34 / 2047.34 s case that v1's float rule
missed); the camera model, its Jacobian, the Jacobi eigen-solver and the DLT against independent references;
synthetic multi-view triangulation (noise-free and noisy, OPENCV and distortion-free cameras) against the truth and
against an independent nonlinear least-squares fit; a point seen only by held-out views is dropped; held-out
observations never influence any result (perturbing them changes nothing, bit for bit); the depth, error and angle
filters; colour sampling and rounding; the subsample rule and the line format of twin_prep.make; the fixed-timestamp
npz writer; the gated CSV on a tiny synthetic manifest (and, when the v1 files exist, on the v1 root).
Added by the fix round: distinct-frame counts and the 'fewer_than_2_distinct_kept_images' label (a relabel only:
no other result changes); the duplicate-keypoint separation; 'verify' on a synthetic data folder (tampered data,
a held-out frame in images/, a changed frame and a missing prep.json are refused); the path-flag guards of
twin_diag.py and twin_feature_gap.py (they refuse before writing anything; the v1 analysis files keep their hashes).
Temporary files go to work/out/cmp728/dev/twin_v2_build/ (or --tmp DIR) and are removed.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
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
import twin_clean as TC  # noqa: E402

import pycolmap  # noqa: E402

TMP_PARENT = os.path.join(TC.OUT, "dev", "twin_v2_build")
REAL_PARAMS = [976.0772588472522, 986.3235067609775, 960.0, 540.0, 0.006619169703509104, -0.002436542335625259,
               0.001766989479658935, 0.0006407304701363892]          # the Kat_1 model's OPENCV camera


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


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


def observe(cam, R, t, X, pids=None):
    """Observations (pid, row, xy) of points X in every camera where they project inside the frame, sorted."""
    pids = np.arange(1, len(X) + 1) if pids is None else np.asarray(pids)
    o_pid, o_row, o_xy = [], [], []
    for j, (p, x) in enumerate(zip(pids, X)):
        for k in range(len(R)):
            xc = R[k] @ x + t[k]
            if xc[2] <= 0:
                continue
            uv = np.asarray(cam.img_from_cam(xc.reshape(1, 3)), float)[0]
            if 0 <= uv[0] < 1920 and 0 <= uv[1] < 1080:
                o_pid.append(p)
                o_row.append(k)
                o_xy.append(uv)
    return np.array(o_pid, np.int64), np.array(o_row, np.int64), np.array(o_xy, float)


def all_equal(a, b):
    keys = ("status", "X", "X0", "err_max", "err_mean", "ang", "angf", "min_depth", "n_iter", "n_kept", "n_orig",
            "n_img_kept", "n_img_orig")
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in keys)


# ----------------------------------------------------------------------------------------------------------- tests
def test_time_parsing_and_edge():
    assert TC.t_cs("Kat_2d_0086_t2048.34s.jpg") == 204834
    assert TC.t_cs("Kat_2d_0083_t2047.34s.jpg") == 204734
    assert TC.t_cs("Kat_1d_0001_t0000.00s.jpg") == 0
    assert TC.t_cs("Kat_1d_1000_t2515.67s.jpg") == 251567
    for bad in ("Kat_2d_0086_t2048.3s.jpg", "Kat_2d_0086_t2048.333s.jpg", "Kat_2d_0086_t2048s.jpg",
                "Kat_3d_0001_t0000.00s.jpg", "Kat_2d_0086_t2048.34s.png", "x.jpg"):
        assert raises(ValueError, TC.t_cs, bad), bad
    # the v1 float rule: 2048.34 - 1.0 is 2047.3400000000001 > 2047.34, so bisect_left misses the exact edge
    assert 2048.34 - 1.0 > 2047.34
    assert abs(TC.t_cs("Kat_2d_0086_t2048.34s.jpg") - TC.t_cs("Kat_2d_0083_t2047.34s.jpg")) == 100
    names = ["Kat_2d_0080_t2046.33s.jpg", "Kat_2d_0081_t2046.34s.jpg", "Kat_2d_0083_t2047.34s.jpg",
             "Kat_2d_0086_t2048.34s.jpg", "Kat_2d_0087_t2048.35s.jpg", "Kat_2d_0090_t2049.01s.jpg"]
    held = TC.holdout_names(names, ["Kat_2d_0083_t2047.34s.jpg"])
    assert held == ["Kat_2d_0081_t2046.34s.jpg", "Kat_2d_0083_t2047.34s.jpg", "Kat_2d_0086_t2048.34s.jpg"], held
    # v1's rule (twin_holdout.py: float seconds, bisect) on the same names misses 2048.34 but keeps 2046.34
    import bisect
    times = [2047.34]
    v1 = []
    for n in names:
        tf = float(n.split("_t")[1][:-len("s.jpg")])
        i = bisect.bisect_left(times, tf - 1.0)
        if i < len(times) and times[i] <= tf + 1.0:
            v1.append(n)
    assert "Kat_2d_0086_t2048.34s.jpg" not in v1 and "Kat_2d_0081_t2046.34s.jpg" in v1, v1
    # several selected frames; 2047.34 is 1.01 s from 2046.33 and 1.67 s from 2049.01, so it is not held
    held2 = TC.holdout_names(names, ["Kat_2d_0080_t2046.33s.jpg", "Kat_2d_0090_t2049.01s.jpg"])
    assert held2 == ["Kat_2d_0080_t2046.33s.jpg", "Kat_2d_0081_t2046.34s.jpg", "Kat_2d_0086_t2048.34s.jpg",
                     "Kat_2d_0087_t2048.35s.jpg", "Kat_2d_0090_t2049.01s.jpg"], held2
    # a selected frame must be a candidate
    assert TC.holdout_names(names, ["Kat_2d_0090_t2049.01s.jpg"]) == [
        "Kat_2d_0086_t2048.34s.jpg", "Kat_2d_0087_t2048.35s.jpg", "Kat_2d_0090_t2049.01s.jpg"]
    assert TC.holdout_names(names, ["Kat_2d_0086_t2048.34s.jpg"]) == [
        "Kat_2d_0083_t2047.34s.jpg", "Kat_2d_0086_t2048.34s.jpg", "Kat_2d_0087_t2048.35s.jpg",
        "Kat_2d_0090_t2049.01s.jpg"]                                     # symmetric edge: 2047.34 at exactly -1.00 s
    assert raises(ValueError, TC.holdout_names, names, ["Kat_2d_0999_t0300.00s.jpg"])
    d = TC.nearest_cs([0, 50, 100, 101, 250], [100])
    assert d.tolist() == [100, 50, 0, 1, 150]


def test_projection_and_jacobian():
    cam = camera()
    rng = np.random.default_rng(1)
    Xc = np.c_[rng.uniform(-2, 2, (500, 2)), rng.uniform(1, 8, 500)]
    ref = np.asarray(cam.img_from_cam(Xc, check_cheirality=False), float)
    uv, J = TC.project_opencv(TC.camera_params(cam), Xc, jac=True)
    assert np.abs(uv - ref).max() < 1e-9, np.abs(uv - ref).max()
    h = 1e-6
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        num = (TC.project_opencv(TC.camera_params(cam), Xc + e) - TC.project_opencv(TC.camera_params(cam), Xc - e)) / (2 * h)
        assert np.abs(num - J[:, :, k]).max() < 1e-4 * (1 + np.abs(num).max()), k
    # undistortion is the inverse of the projection
    xn = np.asarray(cam.cam_from_img(ref), float)
    assert np.abs(xn - Xc[:, :2] / Xc[:, 2:]).max() < 1e-9
    assert raises(ValueError, TC.camera_params, pycolmap.Camera(model="PINHOLE", width=10, height=10,
                                                                 params=[1, 1, 5, 5]))


def test_jacobi():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(200, 4, 6))
    M = A @ A.transpose(0, 2, 1)
    M[:50] = M[:50] * 1e4                       # scale variety
    M[50:60, :, 3] = M[50:60, 3, :] = 0.0       # an exact zero eigenvalue
    w, V, resid = TC.jacobi_eig_sym(M)
    wr, Vr = np.linalg.eigh(M)
    assert (np.abs(np.sort(w, axis=1) - wr).max(axis=1) <= 1e-12 * np.abs(wr).max(axis=1)).all()
    k = np.argmin(w, axis=1)
    v = V[np.arange(len(k)), :, k]
    vr = Vr[:, :, 0]
    assert (1 - np.abs((v * vr).sum(axis=1))).max() < 1e-10
    assert resid.max() < 1e-14, resid.max()
    assert np.abs(V.transpose(0, 2, 1) @ V - np.eye(4)).max() < 1e-12


def test_dlt_and_pycolmap_multiview():
    R, t, X = scene(n_cams=6, n_pts=40, seed=3)
    C = TC.centres(R, t)
    for j in range(len(X)):
        xc = (R @ X[j]) + t
        xn = xc[:, :2] / xc[:, 2:]
        Xd, _ = TC.dlt(R[None], t[None], C[None], xn[None])
        assert np.abs(Xd[0] - X[j]).max() < 1e-9
        rays = np.c_[xn, np.ones(len(xn))]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        Xp = np.asarray(pycolmap.triangulate_multi_view_point([np.c_[R[k], t[k]] for k in range(len(R))], rays),
                        float).ravel()
        assert np.abs(Xp - X[j]).max() < 1e-8


def test_noise_free_and_noisy():
    for params in (REAL_PARAMS, REAL_PARAMS[:4] + [0, 0, 0, 0]):
        cam = camera(params)
        R, t, X = scene(seed=4)
        pid, row, xy = observe(cam, R, t, X)
        held = np.zeros(len(R), bool)
        held[[0, 4, 9]] = True
        r = TC.clean_points(pid, row, xy, R, t, held, cam)
        ok = r["status"] == TC.ST_KEPT
        assert ok.sum() > 250, ok.sum()
        assert np.abs(r["X"][ok] - X[ok]).max() < 1e-6
        assert r["err_max"][ok].max() < 1e-6
        nk = np.array([((pid == p) & ~held[row]).sum() for p in r["pids"]])
        assert np.array_equal(nk, r["n_kept"])
        # noisy observations: the result is the least-squares optimum on the kept observations
        rng = np.random.default_rng(5)
        xyn = xy + rng.normal(0, 0.5, xy.shape)
        rn = TC.clean_points(pid, row, xyn, R, t, held, cam)
        okn = rn["status"] == TC.ST_KEPT
        assert okn.sum() > 200, okn.sum()
        dist = np.linalg.norm(rn["X"][okn] - X[okn], axis=1)
        assert np.median(dist) < 0.01 and dist.max() < 0.08, (np.median(dist), dist.max())
        from scipy.optimize import least_squares
        for j in np.flatnonzero(okn)[:40]:
            m = (pid == rn["pids"][j]) & ~held[row]

            def fun(p, m=m):
                xc = np.einsum("kij,j->ki", R[row[m]], p) + t[row[m]]
                return (np.asarray(cam.img_from_cam(xc, check_cheirality=False), float) - xyn[m]).ravel()
            ls = least_squares(fun, rn["X0"][j], method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)
            assert np.abs(ls.x - rn["X"][j]).max() < 1e-7, np.abs(ls.x - rn["X"][j]).max()
            e = np.sqrt((fun(rn["X"][j]).reshape(-1, 2) ** 2).sum(1))
            assert abs(e.max() - rn["err_max"][j]) < 1e-9 and abs(e.mean() - rn["err_mean"][j]) < 1e-9
        # the LM refinement does not increase the cost of the linear estimate
        P = TC.camera_params(cam)
        for j in np.flatnonzero(okn)[:40]:
            m = (pid == rn["pids"][j]) & ~held[row]
            c0 = TC.reproj_cost(R[row[m]][None], t[row[m]][None], xyn[m][None], rn["X0"][j][None], P)[0]
            c1 = TC.reproj_cost(R[row[m]][None], t[row[m]][None], xyn[m][None], rn["X"][j][None], P)[0]
            assert c1 <= c0 + 1e-12


def test_heldout_views_are_dropped_and_never_influence():
    cam = camera()
    R, t, X = scene(seed=6)
    pid, row, xy = observe(cam, R, t, X)
    held = np.zeros(len(R), bool)
    held[[1, 2, 6, 10]] = True
    # point 1: keep only its held-out observations; point 2: one kept observation plus held-out ones
    keep = np.ones(len(pid), bool)
    keep[(pid == 1) & ~held[row]] = False
    m2 = np.flatnonzero((pid == 2) & ~held[row])
    keep[m2[1:]] = False
    pid, row, xy = pid[keep], row[keep], xy[keep]
    assert ((pid == 1) & held[row]).sum() >= 2 and ((pid == 2) & ~held[row]).sum() == 1
    rng = np.random.default_rng(7)
    xy = xy + rng.normal(0, 0.3, xy.shape)
    r1 = TC.clean_points(pid, row, xy, R, t, held, cam)
    st = dict(zip(r1["pids"].tolist(), r1["status"].tolist()))
    assert st[1] == TC.ST_LT2 and st[2] == TC.ST_LT2
    assert np.isnan(r1["X"][0]).all() and np.isnan(r1["X"][1]).all()
    # perturb every held-out observation wildly: nothing changes, bit for bit
    xy2 = xy.copy()
    hm = held[row]
    xy2[hm] += rng.normal(0, 300.0, (hm.sum(), 2))
    r2 = TC.clean_points(pid, row, xy2, R, t, held, cam)
    assert all_equal(r1, r2)
    # ... and moving all held-out observations to one pixel changes nothing either
    xy3 = xy.copy()
    xy3[hm] = [5.0, 5.0]
    assert all_equal(r1, TC.clean_points(pid, row, xy3, R, t, held, cam))
    # a different holdout does change the results (the test is sensitive)
    held_b = held.copy()
    held_b[3] = True
    assert not all_equal(r1, TC.clean_points(pid, row, xy, R, t, held_b, cam))
    # the kept observations of a point are exactly its observations in kept images
    pos, owner = TC.kept_obs_of(r1, np.arange(len(r1["pids"])))
    assert not held[row[r1["kidx"][pos]]].any()
    # batch independence: a track's result does not depend on the other tracks of its batch
    one = np.flatnonzero(r1["status"] == TC.ST_KEPT)[5]
    m = pid == r1["pids"][one]
    r_one = TC.clean_points(pid[m], row[m], xy[m], R, t, held, cam)
    assert np.array_equal(r_one["X"][0], r1["X"][one]) and r_one["err_max"][0] == r1["err_max"][one]
    # unsorted observations are refused
    assert raises(ValueError, TC.clean_points, pid[::-1], row[::-1], xy[::-1], R, t, held, cam)


def test_filters():
    cam = camera()
    target = np.zeros(3)
    # angle: two cameras 0.10 apart at distance 6 (about 0.95 deg) -> dropped; 0.32 apart (about 3 deg) -> kept
    for base, want in ((0.10, TC.ST_ANGLE), (0.32, TC.ST_KEPT)):
        Rs, ts = [], []
        for x in (-base / 2, base / 2):
            R, t = look_at(np.array([x, -6.0, 0.0]), target)
            Rs.append(R)
            ts.append(t)
        R, t = np.array(Rs), np.array(ts)
        X = np.array([[0.05, 0.1, 0.02]])
        pid, row, xy = observe(cam, R, t, X)
        r = TC.clean_points(pid, row, xy, R, t, np.zeros(2, bool), cam)
        assert r["status"][0] == want, (base, r["status"][0], r["ang"][0])
        ang_ref = np.degrees(pycolmap.calculate_triangulation_angle(TC.centres(R, t)[0], TC.centres(R, t)[1], X[0]))
        assert abs(r["ang"][0] - ang_ref) < 1e-6 and abs(r["angf"][0] - ang_ref) < 1e-6
    # the angle threshold is inclusive at 2.0 deg and uses the largest pair
    r = TC.clean_points(pid, row, xy, R, t, np.zeros(2, bool), cam, min_angle_deg=float(r["ang"][0]))
    assert r["status"][0] == TC.ST_KEPT
    # reprojection: one of three observations moved by 10 px -> dropped
    R, t, X = scene(n_cams=3, n_pts=1, seed=8)
    pid, row, xy = observe(cam, R, t, X)
    assert len(pid) == 3
    r = TC.clean_points(pid, row, xy, R, t, np.zeros(3, bool), cam)
    assert r["status"][0] == TC.ST_KEPT
    xy[1, 0] += 10.0
    r = TC.clean_points(pid, row, xy, R, t, np.zeros(3, bool), cam)
    assert r["status"][0] == TC.ST_ERROR and r["err_max"][0] > 2.0
    # the same point passes with a looser bound, and the bound is inclusive
    r2 = TC.clean_points(pid, row, xy, R, t, np.zeros(3, bool), cam, err_max_px=float(r["err_max"][0]))
    assert r2["status"][0] == TC.ST_KEPT
    # depth: a point in front of camera A and behind camera B (B looks away from it) -> dropped
    RA, tA = look_at(np.array([0.0, -6.0, 0.0]), np.zeros(3))
    RB, tB = look_at(np.array([0.0, 6.0, 0.0]), np.array([0.0, 12.0, 0.0]))
    R, t = np.array([RA, RB]), np.array([tA, tB])
    X = np.array([0.05, 0.0, 0.03])
    xy = np.array([np.asarray(cam.img_from_cam((R[k] @ X + t[k]).reshape(1, 3), check_cheirality=False), float)[0]
                   for k in range(2)])
    assert (R[1] @ X + t[1])[2] < 0
    r = TC.clean_points(np.array([1, 1]), np.array([0, 1]), xy, R, t, np.zeros(2, bool), cam)
    assert r["status"][0] == TC.ST_DEPTH and r["min_depth"][0] < 0, r["status"][0]
    assert np.abs(r["X"][0] - X).max() < 1e-6


def test_colours_subsample_format_npz():
    # bilinear at (x - 0.5, y - 0.5) is exact for a linear image; BGR in, RGB out; clamped at the border
    H, W = 40, 60
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    img = np.stack([2 * xx + 1, xx + 3 * yy, yy + 7], axis=-1)           # B, G, R planes (float to keep it exact)
    xy = np.array([[10.5, 20.5], [10.25, 3.75], [30.0, 12.9], [0.2, 0.2], [59.9, 39.9]])
    s = TC.bilinear_rgb(img, xy)
    u = np.clip(xy[:, 0] - 0.5, 0, W - 1)
    v = np.clip(xy[:, 1] - 0.5, 0, H - 1)
    ref = np.stack([v + 7, u + 3 * v, 2 * u + 1], axis=1)
    assert np.abs(s - ref).max() < 1e-12
    rgb = TC.mean_rgb(np.array([[2.0, 0.4, 254.6], [3.0, 0.6, 255.6], [10.0, 10.0, 10.0]]), np.array([0, 0, 1]), 2)
    assert rgb.tolist() == [[3, 1, 255], [10, 10, 10]]                   # 2.5 -> 3 (half up), clipped at 255
    assert raises(RuntimeError, TC.mean_rgb, np.zeros((1, 3)), np.array([0]), 2)
    # subsample: twin_prep.make's rule
    keys = np.random.default_rng(9).permutation(np.arange(5, 3005))
    ids = np.array(sorted(keys.tolist()))
    rng = np.random.default_rng(20261128)
    ref = np.sort(rng.choice(ids, 1000, replace=False))
    assert np.array_equal(TC.subsample_ids(keys, 1000, 20261128), ref)
    assert np.array_equal(TC.subsample_ids(keys[:50], 1000, 20261128), np.sort(keys[:50]))
    # points3D.txt line format of twin_prep.make
    txt = TC.points3d_text(np.array([[1.0000004, -2.5, 3.25]]), np.array([[1, 2, 3]], np.uint8), np.array([0.123456]))
    assert txt == "# 3D point list\n" + "%d %.6f %.6f %.6f %d %d %d %.4f\n" % (1, 1.0000004, -2.5, 3.25, 1, 2, 3, 0.123456)
    # fixed-timestamp npz: equal arrays give equal bytes, np.load reads them back
    tmp = tempfile.mkdtemp(dir=TMP_PARENT)
    try:
        arrs = {"a": np.arange(5, dtype=np.int64), "b": np.linspace(0, 1, 7), "c": np.array([True, False])}
        p1, p2 = os.path.join(tmp, "x1.npz"), os.path.join(tmp, "x2.npz")
        TC.save_npz_fixed(p1, arrs)
        time.sleep(2.1)
        TC.save_npz_fixed(p2, arrs)
        assert open(p1, "rb").read() == open(p2, "rb").read()
        with np.load(p1) as z:
            assert sorted(z.files) == ["a", "b", "c"] and all(np.array_equal(z[k], arrs[k]) for k in arrs)
    finally:
        shutil.rmtree(tmp)
    # nothing may be written into the v1 twin folder
    assert raises(SystemExit, TC.refuse_v1, os.path.join(TC.V1_ROOT, "x.txt"))
    assert raises(SystemExit, TC.write_text, os.path.join(TC.V1_ROOT, "data_1d", "prep.json"), "x")
    assert not TC.inside(os.path.join(TC.OUT, "twin_v2", "a"), TC.V1_ROOT)


def _write_csv(path, rows, fields, **kw):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, **kw)
        w.writeheader()
        w.writerows(rows)


def test_gated_synthetic():
    tmp = tempfile.mkdtemp(dir=TMP_PARENT)
    try:
        tw = os.path.join(tmp, "twin_x")
        os.makedirs(os.path.join(tw, "crops", "noise"))
        crops = {}
        for k, cid in enumerate(["noise_1d_S1_tour0", "noise_2d_S2_tour1", "noise_1d_S3_tour2"]):
            rp = "twin_x/crops/noise/%s.jpg" % cid
            data = ("fake bytes %d" % k).encode()
            with open(os.path.join(tmp, rp), "wb") as f:
                f.write(data)
            crops[cid] = (rp, hashlib.sha256(data).hexdigest())
        twin = [{"crop_id": "noise_1d_S1_tour0", "variant": "noise", "floor_code": "1d", "frame": "Kat_1d_0001_t0000.00s.jpg",
                 "psnr_frame_db": "20.5", "gate_pass": "1"},
                {"crop_id": "noise_2d_S2_tour1", "variant": "noise", "floor_code": "2d", "frame": "Kat_2d_0002_t0000.33s.jpg",
                 "psnr_frame_db": "19.2", "gate_pass": "0"},
                {"crop_id": "noise_1d_S3_tour2", "variant": "noise", "floor_code": "1d", "frame": "Kat_1d_0003_t0002.00s.jpg",
                 "psnr_frame_db": "25.123", "gate_pass": "1"}]
        for r in twin:
            r["twin_crop_path"], r["sha256"] = crops[r["crop_id"]]
        _write_csv(os.path.join(tw, "twin_manifest.csv"), twin,
                   ["crop_id", "variant", "floor_code", "frame", "psnr_frame_db", "gate_pass", "twin_crop_path", "sha256"])
        real = [{"crop_id": "noise_1d_S3_tour2", "variant": "noise", "floor": "Kat_1", "tour": "2", "column_id": "1d_S3",
                 "frame": "Kat_1d_0003_t0002.00s.jpg", "x0": "1"},
                {"crop_id": "noise_1d_S1_tour0", "variant": "noise", "floor": "Kat_1", "tour": "0", "column_id": "1d_S1",
                 "frame": "Kat_1d_0001_t0000.00s.jpg", "x0": "2"},
                {"crop_id": "noise_2d_S2_tour1", "variant": "noise", "floor": "Kat_2", "tour": "1", "column_id": "2d_S2",
                 "frame": "Kat_2d_0002_t0000.33s.jpg", "x0": "3"}]
        real_path = os.path.join(tmp, "crops_manifest.csv")
        _write_csv(real_path, real, list(real[0]))
        info = TC.cmd_gated(tw, real_manifest=real_path, root=tmp)
        want = ("crop_id,variant,floor,tour,column_id,frame,psnr_frame_db,crop_path,sha256\n"
                "noise_1d_S1_tour0,noise,Kat_1,0,1d_S1,Kat_1d_0001_t0000.00s.jpg,20.5,%s,%s\n"
                "noise_1d_S3_tour2,noise,Kat_1,2,1d_S3,Kat_1d_0003_t0002.00s.jpg,25.123,%s,%s\n"
                % (crops["noise_1d_S1_tour0"] + crops["noise_1d_S3_tour2"])).encode()
        got = open(os.path.join(tw, "twin_manifest_gated.csv"), "rb").read()
        assert got == want, got
        assert info["n_gated"] == 2 and info["sha256"] == hashlib.sha256(want).hexdigest()
        assert TC.cmd_gated(tw, real_manifest=real_path, root=tmp)["state"] == "identical file already present"
        # an existing output with other bytes is an error
        other = os.path.join(tmp, "other.csv")
        with open(other, "wb") as f:
            f.write(b"x")
        assert raises(SystemExit, TC.cmd_gated, tw, other, real_path, tmp)
        # a tampered crop file, a frame mismatch and a contradictory gate are errors
        with open(os.path.join(tmp, crops["noise_1d_S3_tour2"][0]), "ab") as f:
            f.write(b"!")
        assert raises(SystemExit, TC.cmd_gated, tw, os.path.join(tmp, "g2.csv"), real_path, tmp)
        bad = [dict(r) for r in twin]
        bad[0]["frame"] = "Kat_1d_0009_t0009.00s.jpg"
        assert raises(SystemExit, TC.gated_rows, bad, real)
        bad = [dict(r) for r in twin]
        bad[1]["gate_pass"] = "1"
        assert raises(SystemExit, TC.gated_rows, bad, real)
        bad = [dict(r) for r in twin]
        bad[1]["floor_code"] = "1d"
        assert raises(SystemExit, TC.gated_rows, bad, real)
        assert raises(SystemExit, TC.gated_rows, twin + [twin[0]], real)
    finally:
        shutil.rmtree(tmp)


def test_gated_v1_equivalence():
    v1 = os.path.join(TC.V1_ROOT, "twin_manifest_gated.csv")
    if not os.path.exists(v1):
        print("  (v1 gated manifest absent: skipped)")
        return
    tmp = tempfile.mkdtemp(dir=TMP_PARENT)
    try:
        info = TC.cmd_gated(TC.V1_ROOT, os.path.join(tmp, "gated_v1.csv"))
        assert open(os.path.join(tmp, "gated_v1.csv"), "rb").read() == open(v1, "rb").read()
        assert info["sha256"] == TC.sha256_file(v1)
        assert raises(SystemExit, TC.cmd_gated, TC.V1_ROOT)          # never written into the v1 folder
    finally:
        shutil.rmtree(tmp)


def test_distinct_frames_and_one_frame_label():
    cam = camera()
    R, t, _ = scene(n_cams=4, n_pts=1, seed=11)
    held = np.array([False, False, False, True])

    def px(k, x):
        return np.asarray(cam.img_from_cam((R[k] @ x + t[k]).reshape(1, 3)), float)[0]
    xa, xb, xc, xd = (np.array(v) for v in ([0.1, 0.2, 0.0], [-0.3, 0.1, 0.2], [0.2, -0.2, 0.1], [0.0, 0.3, -0.2]))
    obs = [(1, 0, px(0, xa)), (1, 0, px(0, xa) + [1.5, 0.0]),                    # A: two keypoints, one frame
           (2, 0, px(0, xb)), (2, 1, px(1, xb)), (2, 1, px(1, xb) + [0.5, 0.0]), (2, 2, px(2, xb)),  # B: duplicate
           (3, 0, px(0, xc)), (3, 0, px(0, xc)),                                 # C: identical keypoints, one frame
           (4, 1, px(1, xd)), (4, 3, px(3, xd))]                                 # D: one kept element (3 is held)
    pid = np.array([o[0] for o in obs])
    row = np.array([o[1] for o in obs])
    xy = np.array([o[2] for o in obs])
    r = TC.clean_points(pid, row, xy, R, t, held, cam)
    assert r["n_kept"].tolist() == [2, 4, 2, 1] and r["n_img_kept"].tolist() == [1, 3, 1, 1], r["n_img_kept"]
    assert r["n_orig"].tolist() == [2, 4, 2, 2] and r["n_img_orig"].tolist() == [1, 3, 1, 2]
    assert r["status"].tolist() == [TC.ST_ONE_IMAGE, TC.ST_KEPT, TC.ST_ONE_IMAGE, TC.ST_LT2], r["status"]
    assert np.abs(r["X"][1] - xb).max() < 0.05 and r["err_max"][1] < 0.5
    # the label is a relabel only: track B alone gives bit-identical results, and A and C keep their values
    m = pid == 2
    rb = TC.clean_points(pid[m], row[m], xy[m], R, t, held, cam)
    for k in ("X", "X0", "err_max", "err_mean", "ang", "min_depth"):
        assert np.array_equal(rb[k][0], r[k][1], equal_nan=True), k
    assert TC.STATUS_NAMES[TC.ST_ONE_IMAGE] == "fewer_than_2_distinct_kept_images"
    assert sorted(TC.STATUS_ORDER) == sorted(TC.STATUS_NAMES)
    # duplicate separation: A 1.5 px, B 0.5 px, C 0, D none
    per_track, groups = TC.duplicate_separation(r, pid, xy, row)
    assert np.allclose(per_track, [1.5, 0.5, 0.0, 0.0]) and np.allclose(sorted(groups), [0.0, 0.5, 1.5])
    assert r["n_one_frame_tracks_passing_the_other_filters"] == 0
    # a track with >= 2 kept elements in one frame never reaches 'kept', whatever the thresholds
    r2 = TC.clean_points(pid, row, xy, R, t, held, cam, err_max_px=1e9, min_angle_deg=0.0)
    assert r2["status"][0] == TC.ST_ONE_IMAGE and r2["status"][2] == TC.ST_ONE_IMAGE
    assert r2["status"][1] == TC.ST_KEPT


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def test_verify_synthetic():
    tmp = tempfile.mkdtemp(dir=TMP_PARENT)
    try:
        d = os.path.join(tmp, "data_1d")
        sp = os.path.join(d, "sparse", "0")
        im = os.path.join(d, "images")
        os.makedirs(sp)
        os.makedirs(im)
        names = ["Kat_1d_0001_t0000.00s.jpg", "Kat_1d_0002_t0000.33s.jpg"]
        hold = os.path.join(tmp, "holdout_1d.txt")
        TC.write_text(hold, "Kat_1d_0003_t0000.67s.jpg\n")
        texts = {"cameras.txt": "# Camera list\n1 PINHOLE 1920 1080 1 1 960 540\n",
                 "images.txt": "# Image list\n" + "".join("%d 1 0 0 0 0 0 0 1 %s\n\n" % (k, n)
                                                         for k, n in enumerate(names, 1)),
                 "points3D.txt": "# 3D point list\n1 0.000000 0.000000 0.000000 1 2 3 0.1000\n"}
        for f, s in texts.items():
            TC.write_text(os.path.join(sp, f), s)
        TC.save_npz_fixed(os.path.join(d, "points_source.npz"), {"a": np.arange(3)})
        frames = {}
        for k, n in enumerate(names):
            frames[n] = ("frame bytes %d" % k).encode()
            with open(os.path.join(im, n), "wb") as f:
                f.write(frames[n])
        lines = ["%s  %s" % (hashlib.sha256(frames[n]).hexdigest(), n) for n in names]
        info = {"floor": "1d", "script_sha256": TC.sha256_file(os.path.abspath(TC.__file__)), "n_images_kept": 2,
                "holdout_file": TC.rel(hold), "inputs_sha256": {TC.rel(hold): TC.sha256_file(hold)},
                "outputs_sha256": {f: TC.sha256_file(os.path.join(d, f) if f.endswith(".npz") else os.path.join(sp, f))
                                   for f in TC.DATA_FILES},
                "images": {"sha256_of_name_hash_list": hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()}}
        pj = os.path.join(d, "prep.json")
        TC.write_text(pj, json.dumps(info))
        assert _quiet(TC.verify, "1d", d)["ok"]
        assert raises(SystemExit, _quiet, TC.verify, "2d", d)                              # another floor
        TC.write_text(os.path.join(sp, "points3D.txt"), texts["points3D.txt"] + "2 1 1 1 1 1 1 0.1\n")
        assert raises(SystemExit, _quiet, TC.verify, "1d", d)                              # tampered data file
        TC.write_text(os.path.join(sp, "points3D.txt"), texts["points3D.txt"])
        assert _quiet(TC.verify, "1d", d)["ok"]
        with open(os.path.join(im, "Kat_1d_0003_t0000.67s.jpg"), "wb") as f:              # a held-out frame
            f.write(b"x")
        assert raises(SystemExit, _quiet, TC.verify, "1d", d)
        os.remove(os.path.join(im, "Kat_1d_0003_t0000.67s.jpg"))
        with open(os.path.join(im, names[1]), "wb") as f:                                 # a changed frame
            f.write(b"other bytes")
        assert raises(SystemExit, _quiet, TC.verify, "1d", d)
        with open(os.path.join(im, names[1]), "wb") as f:
            f.write(frames[names[1]])
        assert _quiet(TC.verify, "1d", d)["ok"]
        TC.write_text(hold, "Kat_1d_0002_t0000.33s.jpg\n")                                # holdout changed
        assert raises(SystemExit, _quiet, TC.verify, "1d", d)
        TC.write_text(hold, "Kat_1d_0003_t0000.67s.jpg\n")
        os.remove(pj)                                                                      # prep did not finish
        assert raises(SystemExit, _quiet, TC.verify, "1d", d)
    finally:
        shutil.rmtree(tmp)


def test_path_flag_guards():
    import twin_diag as TD
    import twin_feature_gap as TF
    v1_out = [os.path.join(TD.OUT, "twin_diag.json"), os.path.join(TF.OUT, "twin_feature_gap.json")]
    before = {p: TC.sha256_file(p) for p in v1_out if os.path.exists(p)}
    v2_root = os.path.join(TC.OUT, "twin_v2_guard_test_absent")
    assert not os.path.exists(v2_root)
    # a non-default input with the default (v1) output file: refused before anything is read or written
    assert raises(SystemExit, TD.main, v2_root, None)
    assert raises(SystemExit, TD.main, v2_root, os.path.join(TD.OUT, "twin_diag.json"))
    assert raises(SystemExit, TF.main, os.path.join(v2_root, "twin_manifest_gated.csv"), "twin_noise", None)
    assert raises(SystemExit, TF.main, TF.GATED, "twin_v2_noise", None)
    assert raises(SystemExit, TF.main, TF.GATED, "twin_v2_noise", os.path.join(TF.OUT, "twin_feature_gap.json"))
    # (the all-defaults call is the v1 run itself and is never made here: it would rewrite the v1 file)
    # features that do not belong to the gated crops are refused (here: the real crops' features as 'twin' features)
    if os.path.exists(TF.GATED) and os.path.exists(os.path.join(TF.FEAT, "real_noise.npz")):
        tmp = tempfile.mkdtemp(dir=TMP_PARENT)
        try:
            out = os.path.join(tmp, "gap.json")
            assert raises(SystemExit, _quiet, TF.main, TF.GATED, "real_noise", out)
            assert not os.path.exists(out)
        finally:
            shutil.rmtree(tmp)
    assert {p: TC.sha256_file(p) for p in v1_out if os.path.exists(p)} == before
    assert not os.path.exists(v2_root)


def main():
    global TMP_PARENT
    if "--tmp" in sys.argv:
        TMP_PARENT = os.path.abspath(sys.argv[sys.argv.index("--tmp") + 1])
    os.makedirs(TMP_PARENT, exist_ok=True)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        t0 = time.time()
        fn()
        print("ok  %-50s %.1f s" % (fn.__name__, time.time() - t0))
    print("all %d tests passed" % len(tests))


if __name__ == "__main__":
    main()
