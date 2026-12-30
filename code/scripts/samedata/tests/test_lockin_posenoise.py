"""Tests of scripts/samedata/lockin_posenoise.py (lock-in protocol v1, Section 5). CPU only, seconds.

Synthetic inputs for the pose algebra, the draws, the projection and the scoring; two real rows per storey for the
level-0 identity and the cut (frames are read as bytes by the code, never viewed). Every file is written under
pytest's tmp_path; the module's output root is pointed there and its LOG.md line is switched off.
"""
from __future__ import annotations

import functools
import json
import math
import os
import re
import sys

import numpy as np
import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.insert(0, _SAMEDATA)

import lockin_posenoise as P  # noqa: E402
import croprule as CR  # noqa: E402  (put on sys.path by lockin_posenoise)
import realtest_score3 as S  # noqa: E402

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def _point_out(mp, root) -> None:
    mp.setattr(P, "LOCKIN", str(root))
    mp.setattr(P, "OUT", os.path.join(str(root), "posenoise"))
    mp.setattr(P, "SCORE_OUT", os.path.join(str(root), "posenoise_s123.json"))
    mp.setattr(P, "LOG", False)


_ctx = functools.lru_cache(maxsize=None)(P.storey_ctx)


@pytest.fixture(scope="module")
def cut_root(tmp_path_factory):
    """Levels 0 and 4 cut from the first two rows of each storey (6 crops per level), once for the module."""
    root = tmp_path_factory.mktemp("lockin")
    with pytest.MonkeyPatch.context() as mp:
        _point_out(mp, root)
        mp.setattr(P, "storey_ctx", _ctx)
        c0 = P.cut_level(0, limit=2)
        c4 = P.cut_level(4, limit=2)
    return root, c0, c4


# ----------------------------------------------------------------------------------------------- protocol values
def test_levels_are_the_protocols():
    assert P.LEVELS == ((0.0, 0.0), (0.05, 0.5), (0.10, 1.0), (0.25, 2.5), (0.50, 5.0))
    text = open(os.path.join(P.REPO, P.PROTOCOL), encoding="utf-8").read()
    sec = " ".join(text.split("## 5. Pose-noise sensitivity")[1].split("## 6.")[0].split())
    assert "(0, 0), (0.05 m, 0.5 deg), (0.10 m, 1 deg), (0.25 m, 2.5 deg), (0.50 m, 5 deg)" in sec
    assert "seed 0" in sec and "below 0.5" in sec
    assert P.SEED == 0 and P.IOU_BAR == 0.5 and P.JPEG_QUALITY == 95 and P.VLM_ARM == "isaac_varied"


# ----------------------------------------------------------------------------------------------- pose algebra
def test_angles_of_inverts_cam_matrix():
    rng = np.random.default_rng(1)
    for _ in range(500):
        yaw, pitch, roll = rng.uniform(-math.pi, math.pi), rng.uniform(-1.2, 1.2), rng.uniform(-0.6, 0.6)
        R = CR.cam_matrix(yaw, pitch, roll)
        y2, p2, r2 = P.angles_of(R)
        assert np.abs(CR.cam_matrix(y2, p2, r2) - R).max() < 1e-12
        assert abs(math.remainder(y2 - yaw, 2 * math.pi)) < 1e-9 and abs(p2 - pitch) < 1e-9 and abs(r2 - roll) < 1e-9


def test_rodrigues_is_the_requested_rotation():
    rng = np.random.default_rng(2)
    for _ in range(100):
        a = rng.standard_normal(3)
        a /= np.linalg.norm(a)
        ang = rng.uniform(0, 0.2)
        M = P.rodrigues(a, ang)
        assert np.abs(M @ M.T - np.eye(3)).max() < 1e-12 and abs(np.linalg.det(M) - 1) < 1e-12
        assert np.abs(M @ a - a).max() < 1e-12
        assert abs(math.acos(max(-1.0, min(1.0, (np.trace(M) - 1) / 2))) - ang) < 1e-7


def test_perturb_pose_moves_and_turns_by_the_draw():
    t = {"name": "f", "x": -100.25, "y": 7.5, "yaw_deg": 123.4, "pitch_deg": 3.1, "roll_deg": -2.2}
    same, h = P.perturb_pose(t, 1.31, np.zeros(3), np.array([0.0, 0.0, 1.0]), 0.0)
    assert same == t and h == 1.31
    axis = np.array([0.3, -0.5, 0.8])
    axis /= np.linalg.norm(axis)
    t2, h2 = P.perturb_pose(t, 1.31, np.array([0.1, -0.2, 0.05]), axis, 2.5)
    assert abs(t2["x"] - (t["x"] + 0.1)) < 1e-12 and abs(t2["y"] - (t["y"] - 0.2)) < 1e-12
    assert abs(h2 - 1.36) < 1e-12
    R0, R1 = P.cam_of(t), P.cam_of(t2)
    rel = R1.T @ R0                       # Rot(axis, angle)^T from R1 = R0 Rot^T
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(rel) - 1) / 2))))
    assert abs(ang - 2.5) < 1e-7
    assert np.abs(R0 @ P.rodrigues(axis, math.radians(2.5)).T - R1).max() < 1e-9


def test_draws_are_common_scaled_and_order_free():
    codes = [f"T{s}{i:03d}" for s in (1, 2, 3) for i in range(1, 201)]
    d1 = P.draws(codes)
    d2 = P.draws(list(reversed(codes)))
    for c in codes:
        assert np.array_equal(d1[c][0], d2[c][0]) and np.array_equal(d1[c][1], d2[c][1]) and d1[c][2] == d2[c][2]
        assert abs(np.linalg.norm(d1[c][1]) - 1) < 1e-12
    c = codes[17]
    t1, a1, r1 = P.offsets(d1[c], 1)
    for k in (2, 3, 4):
        tk, ak, rk = P.offsets(d1[c], k)
        f = P.LEVELS[k][0] / P.LEVELS[1][0]
        assert np.allclose(tk, f * t1) and np.array_equal(ak, a1) and abs(rk - f * r1) < 1e-12
    t0, _, r0 = P.offsets(d1[c], 0)
    assert not t0.any() and r0 == 0.0
    big = P.draws([f"X{i:06d}" for i in range(20000)])
    T = np.array([P.offsets(v, 4)[0] for v in big.values()])
    A = np.array([P.offsets(v, 4)[2] for v in big.values()])
    assert np.allclose(T.std(0), 0.5, atol=0.02) and np.allclose(T.mean(0), 0.0, atol=0.02)
    assert abs(A.mean() - 5.0 * math.sqrt(2 / math.pi)) < 0.1 and (A >= 0).all()


# ----------------------------------------------------------------------------------------------- projection
def _synthetic():
    cam = CR.Camera()
    e = {"guid": "g", "corners": [[4.8, -0.2], [5.2, -0.2], [5.2, 0.2], [4.8, 0.2]]}
    t = {"name": "f", "x": 0.0, "y": 0.0, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    return cam, e, t


def test_element_view_matches_croprule_and_flags_leaving_elements():
    cam, e, t = _synthetic()
    v = P.element_view(t, 1.5, cam, e, (1920, 1080))
    K = np.asarray(e["corners"], float)
    L, R = CR.silhouette_points(K, K.mean(0), np.array([0.0, 0.0, 1.5]), CR.cam_matrix(0.0, 0.0, 0.0), cam)
    assert v["status"] == "ok" and v["in_view_rule"] and v["box_in_frame_share"] == 1.0
    assert np.array_equal(v["L"], L) and v["window"] == [int(x) for x in CR.window_of(L, R, 1920, 1080)]
    assert P.element_view(dict(t, yaw_deg=180.0), 1.5, cam, e, (1920, 1080))["status"] == "behind_camera"
    side = P.element_view(dict(t, yaw_deg=60.0), 1.5, cam, e, (1920, 1080))
    assert side["status"] == "out_of_frame" and not side["in_view_rule"] and side["box"][0] > 1920
    part = P.element_view(dict(t, yaw_deg=43.0), 1.5, cam, e, (1920, 1080))
    assert part["status"] == "ok" and not part["in_view_rule"] and 0 < part["box_in_frame_share"] < 1


def test_window_iou_and_clipping():
    assert P.window_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert P.window_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert P.window_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert P.clip_box([-5, -10, 2000, 500], (1920, 1080)) == [0.0, 0.0, 1920.0, 500.0]


def test_cut_bytes_is_the_test_cut():
    import cv2
    img = (np.arange(60 * 80 * 3) % 251).astype(np.uint8).reshape(60, 80, 3)
    jpg, wh = P.cut_bytes(img, [-10, 5, 30, 100])
    ok, ref = cv2.imencode(".jpg", img[5:60, 0:30], [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert jpg == ref.tobytes() and wh == [30, 55]
    with pytest.raises(ValueError):
        P.cut_bytes(img, [100, 0, 140, 50])


# ----------------------------------------------------------------------------------------------- scoring
def test_metrics_abstain_counts_no_answer_as_a_miss_only():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m0, _ = P.metrics_abstain(y, p, np.zeros(6, bool))
    ref = S.metrics(y, p)
    assert m0["balanced_accuracy"] == ref["balanced_accuracy"] and m0["macro_f1"] == ref["macro_f1"]
    ab = np.array([True, False, False, False, False, False])
    m1, pw = P.metrics_abstain(y, p, ab)
    for other in ((y + 2) % 3,):
        alt = np.where(ab, other, p)
        assert S.metrics(y, alt)["balanced_accuracy"] == m1["balanced_accuracy"]
    assert m1["recall"]["dokulmus"] == 0.0 and m1["no_answer"] == 1 and m1["confusion"][0][3] == 1
    # class 0: tp 0, fp 1 (the last crop), fn 2; class 1: tp 2, fp 1, fn 0; class 2: tp 1, fp 0, fn 1
    f1 = np.mean([0.0, 2 * 2 / (4 + 1), 2 * 1 / (2 + 1)])
    assert m1["macro_f1"] == round(float(f1), 4)
    assert pw[0] != y[0]


def test_paired_diff_is_zero_for_equal_predictions():
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    p = np.array([0, 1, 1, 0, 2, 2, 1, 1])
    d = P.paired_diff(y, p, p)
    assert d["difference"] == 0.0 and d["ci"] == [0.0, 0.0] and d["share_draws_le_0"] == 1.0
    worse = p.copy()
    worse[0] = 1
    assert P.paired_diff(y, worse, p)["difference"] < 0


def test_vlm_batches_retries_and_reports_refused_crops():
    calls = []

    def run_batch(paths):
        calls.append(list(paths))
        if "bad" in paths:
            raise ValueError("refused")
        return [[1.0, 0.0, 0.0] for _ in paths]

    paths = [f"p{i}" for i in range(10)] + ["bad"] + [f"q{i}" for i in range(5)]
    probs, failed = P.vlm_batches(paths, run_batch, size=8)
    assert failed == ["bad"] and len(probs) == 15 and "bad" not in probs
    assert calls[0] == paths[:8] and len(calls) == 1 + 1 + 8


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(json.dumps(obj).encode("utf-8"))


def _row(code, test, status="ok", iou=1.0, selected=True):
    return {"code": code, "test": test, "status": status, "iou_with_original": iou if status == "ok" else 0.0,
            "true_box_share": 1.0 if status == "ok" else 0.0, "dt_m": [0.0, 0.0, 0.0], "rot_deg": 0.0,
            "in_view_rule": status == "ok", "selected_from_pose": selected, "first_target": selected}


def test_score_on_synthetic_levels(tmp_path, monkeypatch):
    _point_out(monkeypatch, tmp_path)
    monkeypatch.setattr(P, "TEST", str(tmp_path / "realtest"))
    monkeypatch.setattr(P, "TESTS", ("bim_s1", "bim_s2"))
    lab = {"A1": ("bim_s1", 0), "A2": ("bim_s1", 1), "A3": ("bim_s1", 2),
           "B1": ("bim_s2", 0), "B2": ("bim_s2", 1), "B3": ("bim_s2", 2)}
    monkeypatch.setattr(P, "labels", lambda: lab)
    monkeypatch.setattr(P, "label_counts", lambda: {})
    rows0 = [_row(c, t) for c, (t, _) in lab.items()]
    rows1 = [_row(c, t, iou=0.3 if c == "A2" else 0.9, selected=c != "B2") for c, (t, _) in lab.items()]
    rows1[0] = _row("A1", "bim_s1", status="out_of_frame")
    for k, rows in ((0, rows0), (1, rows1)):
        _write(os.path.join(P.level_dir(k), "rows.json"), {"level": k, "rows": rows})
        sha = P.sha256_file(os.path.join(P.level_dir(k), "rows.json"))
        right = {c: [0.1, 0.1, 0.1] for c in lab}
        for c, (_, y) in lab.items():
            right[c][y] = 0.8
        if k == 1:
            del right["A1"]                            # no crop: no prediction
            right["B3"] = [0.8, 0.1, 0.1]              # one wrong answer
        for fam, arm in (("dino", "a1"), ("vlm", "isaac_varied")):
            _write(os.path.join(P.level_dir(k), f"pred3_{fam}.json"),
                   {"classes": list(P.CLASSES), "rows_sha256": sha, "model_error": [], "pred": {arm: right}})
    with pytest.raises(SystemExit):
        P.score(allow_missing=False)
    res = P.score(allow_missing=True)
    assert res["balanced_accuracy_by_level"]["dino/a1"][:2] == [1.0, round(2 / 3, 4)]
    m1 = next(m for m in res["models"] if m["family"] == "dino" and m["level"] == 1)
    assert m1["no_answer"] == 1 and m1["confusion"][0] == [1, 0, 0, 1]
    assert m1["recall"] == {"dokulmus": 0.5, "kalipta": 1.0, "filiz": 0.5}
    assert m1["strict"]["no_answer"] == 2 and m1["difference_to_level0"]["difference"] == round(-1 / 3, 4)
    g1 = res["geometry"]["1"]["all"]
    assert g1["share_iou_below_0.5"] == round(2 / 6, 4) and g1["status"]["out_of_frame"] == 1
    assert res["geometry"]["0"]["all"]["share_iou_below_0.5"] == 0.0
    assert len(res["missing_predictions"]) == 3 * 5 - 4
    js = json.load(open(os.path.join(P.level_dir(1), "pred3_dino.json"), encoding="utf-8"))
    del js["pred"]["a1"]["B1"]
    _write(os.path.join(P.level_dir(1), "pred3_dino.json"), js)
    with pytest.raises(SystemExit):
        P.score(allow_missing=True)


# ----------------------------------------------------------------------------------------------- real rows
def test_level0_gives_back_the_test_crops(cut_root):
    root, c0, _ = cut_root
    js = json.load(open(os.path.join(root, "posenoise", "L0", "rows.json"), encoding="utf-8"))
    assert js["level0_checks"] == "passed" and c0["rows"] == 6 and c0["ok"] == 6
    for r in js["rows"]:
        assert r["window"] == r["window_original"] and r["same_as_test_crop"] and r["iou_with_original"] == 1.0
        assert r["first_target"] and r["lr_equal_targets"] and r["true_box_share"] == 1.0 and r["rot_deg"] == 0.0
        assert os.path.isfile(r["path"]) and P.sha256_file(r["path"]) == r["sha256"]
    assert not [d for d in os.listdir(os.path.join(root, "posenoise")) if ".partial-" in d]


def test_level4_follows_the_common_draws(cut_root):
    root, _, c4 = cut_root
    js = json.load(open(os.path.join(root, "posenoise", "L4", "rows.json"), encoding="utf-8"))
    codes = [r["code"] for t in P.TESTS for r in _ctx(t)[0]["rows"]]
    D = P.draws(codes)
    assert js["sigma_t_m"] == 0.5 and js["sigma_r_deg"] == 5.0 and c4["rows"] == 6
    for r in js["rows"]:
        dt, axis, ang = P.offsets(D[r["code"]], 4)
        assert np.allclose(r["dt_m"], dt) and abs(r["rot_deg"] - ang) < 1e-12
        assert 0.0 <= r["iou_with_original"] <= 1.0 and r["status"] in ("ok",) + P.NO_CROP
        if r["status"] == "ok":
            assert os.path.isfile(r["path"]) and r["crop_wh"][0] > 0
        else:
            assert r["path"] is None and r["iou_with_original"] == 0.0


def test_cut_refuses_existing_levels_and_level_without_level0(cut_root, tmp_path, monkeypatch):
    root, _, _ = cut_root
    _point_out(monkeypatch, root)
    with pytest.raises(SystemExit):
        P.cut_level(0, limit=1)
    _point_out(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        P.cut_level(2, limit=1)
    assert not os.path.exists(P.level_dir(2))


def test_predict_with_stand_in_models_then_score(cut_root, monkeypatch):
    root, _, _ = cut_root
    _point_out(monkeypatch, root)
    monkeypatch.setattr(P, "_gpu_ready", lambda: True)
    monkeypatch.setattr(P, "_arms", lambda: ("a1", "a2"))

    def embed(family, paths):
        return np.array([[int(P.sha256_file(p)[i:i + 2], 16) / 255.0 for i in (0, 2, 4)] for p in paths])

    class Head:
        classes_ = np.array([2, 0, 1])

        def predict_proba(self, X):
            Z = np.exp(X)
            return Z / Z.sum(1, keepdims=True)

    monkeypatch.setattr(P, "_embed", embed)
    monkeypatch.setattr(P, "_load_head", lambda arm, family: (Head(), P.__file__))
    monkeypatch.setattr(P, "_vlm_session", lambda: (lambda paths: [[0.2, 0.3, 0.5] for _ in paths], {"arm": "x"}))
    for fam in P.FAMILIES:
        written = P.cmd_predict([0, 4], fam)
        assert len(written) == 2
        assert P.cmd_predict([0, 4], fam) == []
    js = json.load(open(os.path.join(root, "posenoise", "L0", "pred3_dino.json"), encoding="utf-8"))
    rows = json.load(open(os.path.join(root, "posenoise", "L0", "rows.json"), encoding="utf-8"))["rows"]
    X = embed("dino", [r["path"] for r in rows])
    P_ = Head().predict_proba(X)[:, [1, 2, 0]]
    assert np.allclose([js["pred"]["a1"][r["code"]] for r in rows], P_.round(5))
    res = P.score(allow_missing=True)
    assert {(m["family"], m["level"]) for m in res["models"]} == {(f, k) for f in P.FAMILIES for k in (0, 4)}
    assert set(res["level0_vs_test_predictions"]) == set(P.FAMILIES)
    assert all(v["n"] == 0 for v in res["level0_vs_test_predictions"]["dino"].values())   # stand-in arm names
    assert res["level0_vs_test_predictions"]["vlm"]["isaac_varied"]["n"] == 6


def test_predict_refuses_without_gpu(cut_root, monkeypatch):
    root, _, _ = cut_root
    _point_out(monkeypatch, root)
    monkeypatch.setattr(P, "_gpu_ready", lambda: False)
    with pytest.raises(SystemExit, match="GPU"):
        P.cmd_predict([0], "dino")


def test_cli_needs_level():
    with pytest.raises(SystemExit):
        P.main(["cut"])
    assert re.match(r"Pose-noise sensitivity", P.__doc__)
