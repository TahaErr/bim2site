"""Tests of lockin_mapseeds.py: two seeds of one map compared after a similarity alignment."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lockin_mapseeds as M  # noqa: E402


def _rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    th = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _export(path, centres, rots, n_frames):
    poses = []
    for i, (c, R) in enumerate(zip(centres, rots)):
        t = -R @ c
        poses.append({"name": f"X_{i + 1:04d}_t{i / 3:07.2f}s.jpg", "image_id": i, "R_cw": R.tolist(),
                      "t": t.tolist(), "center": list(map(float, c))})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(json.dumps({"floor": "X", "n_frames": n_frames, "registered": len(poses), "poses": poses}).encode())


def test_similarity_recovered_exactly(tmp_path):
    rng = np.random.default_rng(1)
    n = 60
    C = np.cumsum(rng.normal(0, 0.1, (n, 3)), axis=0)
    Rs = [_rot(rng.normal(size=3), rng.uniform(0, 40)) for _ in range(n)]
    S, Q, sh = 2.5, _rot([0.2, 1, 0.3], 70), np.array([3.0, -1.0, 2.0])
    C2 = [(S * Q @ c + sh) for c in C]
    R2 = [R @ Q.T for R in Rs]                     # camera rotation in the new frame: R_cw' = R_cw Q^T
    _export(str(tmp_path / "a" / "sfm.json"), C, Rs, 70)
    _export(str(tmp_path / "b" / "sfm.json"), C2, R2, 70)
    res = M.compare(str(tmp_path / "a" / "sfm.json"), str(tmp_path / "b" / "sfm.json"), metres_per_unit=4.0)
    assert res["common"] == n
    assert res["scale_b_to_a"] == pytest.approx(1 / S, rel=1e-6)
    assert res["position_m"]["median"] < 1e-6
    assert res["rotation_deg"]["median"] < 1e-4


def test_frames_only_in_one_seed_are_counted(tmp_path):
    rng = np.random.default_rng(2)
    C = np.cumsum(rng.normal(0, 0.1, (40, 3)), axis=0)
    Rs = [np.eye(3)] * 40
    _export(str(tmp_path / "a" / "sfm.json"), C, Rs, 50)
    _export(str(tmp_path / "b" / "sfm.json"), C[:30], Rs[:30], 50)
    res = M.compare(str(tmp_path / "a" / "sfm.json"), str(tmp_path / "b" / "sfm.json"), metres_per_unit=1.0)
    assert res["registered_a"] == 40 and res["registered_b"] == 30
    assert res["common"] == 30 and res["only_a"] == 10 and res["only_b"] == 0


def test_tears_reported_with_time(tmp_path):
    n = 120
    C = np.zeros((n, 3))
    C[:, 0] = np.arange(n) * 0.1                   # steady walk, frames every 1/3 s
    C[60:, 0] += 5.0                               # a jump between t=19.67 s and t=20.0 s
    _export(str(tmp_path / "a" / "sfm.json"), C, [np.eye(3)] * n, n)
    tears = M.tears(str(tmp_path / "a" / "sfm.json"))
    assert tears["over_3x"] >= 1
    assert all(18.0 <= t <= 20.5 for t in tears["tear_start_s"])


def test_refuses_existing_output(tmp_path):
    p = tmp_path / "o.json"
    p.write_bytes(b"{}")
    with pytest.raises(SystemExit):
        M.write_once(str(p), {"x": 1})
