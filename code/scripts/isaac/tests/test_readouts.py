"""M4 Task 16: the browser's read-out values (readouts.py) on the trajectory's samples, the camera frames and the LiDAR
sweeps: speed, height, gimbal angle, path length, position error, the element under the crosshair, the return count,
the map size and the nearest obstacle with its sector."""
import math

import numpy as np

import odometry as O
import pointmap as PM
import profiles
import readouts as R
import trajectory as T
from test_trajectory import FlatWorld, drone_content, robot_content


def test_per_sample_rules():
    for kind in ("browser", "device"):
        content = robot_content(kind)
        prof = profiles.profile("robot", kind)
        odo = O.browser_record(content, 5) if kind == "browser" else O.device_record(content, prof, 5)
        rec = R.per_sample(content, odo, prof)
        a, s = content["arrays"], rec["arrays"]
        assert set(s) == {"t", "speed", "height", "gimbal_deg", "path_len", "pos_err"} and rec["meta"] == {}
        np.testing.assert_array_equal(s["t"], a["t"])
        cmd = a["cmd"]
        for k in (0, 1, 9, 10, 11, 25, 400, len(a["t"]) - 1):
            i, r = divmod(k, 10)
            if kind == "browser":
                want = cmd[i - 1, 0] if r == 0 and i >= 1 else (0.0 if k == 0 else cmd[min(i, len(cmd) - 1), 0])
                assert s["speed"][k] == want, k
                row = k // 10
                assert s["path_len"][k] == odo["arrays"]["dist"][row]
                assert s["pos_err"][k] == odo["arrays"]["pos_err"][row]
            else:
                psi = 2 * math.atan2(a["q"][k, 3], a["q"][k, 0])
                assert abs(s["speed"][k] - (a["v"][k, 0] * math.cos(psi) + a["v"][k, 1] * math.sin(psi))) <= 1e-12
                assert s["path_len"][k] == odo["arrays"]["dist"][k] and s["pos_err"][k] == odo["arrays"]["pos_err"][k]
            assert s["height"][k] == a["cam_p"][k, 2] - a["p"][k, 2] and s["gimbal_deg"][k] == 0.0
    d = drone_content()
    dprof = profiles.profile("drone", "device")
    odo = O.device_record(d, dprof, 5)
    rec = R.per_sample(d, odo, dprof)
    a, s = d["arrays"], rec["arrays"]
    assert set(s) == {"t", "speed", "height", "gimbal_deg", "path_len"}
    tops = d["meta"]["floor_tops"]
    for k in (0, 50, 333, len(a["t"]) - 1):
        z = a["p"][k, 2]
        storey = max([j for j, ft in enumerate(tops) if z >= ft - 0.05], default=0)
        assert s["height"][k] == z - tops[storey]
        assert s["speed"][k] == math.hypot(a["v"][k, 0], a["v"][k, 1])
        assert s["gimbal_deg"][k] == a["cam_pitch_up_deg"][k] and s["path_len"][k] == odo["arrays"]["dist"][k]


def test_crosshair_centre_pixel():
    h, w = 1080, 1920
    sem = np.zeros((h, w), np.int32)
    inst = np.zeros((h, w), np.int64)
    depth = np.full((h, w), np.inf, np.float32)
    sem[540, 960], inst[540, 960], depth[540, 960] = 3, 42, 7.25
    ids = {42: {"element": 1234, "role": "column", "state": "formwork"}}
    got = R.crosshair(sem, inst, depth, ids)
    assert got == {"element": 1234, "role": "column", "state": "formwork", "distance_m": 7.25, "cls": 3}
    inst[540, 960] = 0
    assert R.crosshair(sem, inst, depth, ids) == {"element": None, "role": None, "state": None, "distance_m": None,
                                                  "cls": 3}


def test_per_sweep_counts_and_sector():
    prof = profiles.profile("robot", "device")
    pose = {"x": 0.0, "y": 0.0, "z": 0.6, "yaw": 0.0}
    pts = np.array([[2.0, 0.0, 1.0], [0.0, 1.0, 1.0], [5.0, 5.0, 1.0], [np.nan] * 3], np.float32)
    sweep = {"points_scene": pts, "hit": np.array([True, True, True, False]),
             "element": np.array([7, 8, 9, -1]), "cls": np.array([3, 4, 3, 0])}
    pmap = PM.PointMap()
    got = R.per_sweep(sweep, pose, 0.6, pmap, prof)
    assert got["returns"] == 3 and got["map_size"] == 3 and pmap.size == 3
    assert got["sector"] == 2 and abs(got["nearest_m"] - (1.0 - prof["radius"])) <= 1e-6
    again = R.per_sweep(sweep, pose, 0.6, pmap, prof)
    assert again["map_size"] == 3
    empty = R.per_sweep({**sweep, "hit": np.zeros(4, bool)}, pose, 0.6, PM.PointMap(), prof)
    assert empty == {"returns": 0, "map_size": 0, "nearest_m": math.inf, "sector": -1}


def test_per_sample_hand_values():
    """Hand-computed read-outs: a browser robot tour of three commands and two drone samples near a floor top."""
    prof = profiles.profile("robot", "browser")
    res = {"start": [1.0, 2.0, 0.0], "commands": [[0.5, 0.0], [0.2, 0.0], [0.0, 0.0]], "goals": []}
    meta = {"tour": "hand", "seed": 1, "inputs": {}, "dataset": "synthetic", "draw": "d0"}
    content = T.from_ground(res, (1.0, 2.0, 0.0), prof, meta, FlatWorld(), 1)
    odo = O.browser_record(content, 5)
    s = R.per_sample(content, odo, prof)["arrays"]
    assert len(s["t"]) == 31
    want = [0.0] + [0.5] * 10 + [0.2] * 10 + [0.0] * 10
    assert [float(v) for v in s["speed"]] == want
    assert np.abs(s["height"] - 1.43).max() <= 1e-12 and np.all(s["gimbal_deg"] == 0.0)
    p = content["arrays"]["p"]
    for k in (0, 7, 10, 15, 30):
        row = k // 10
        x, y = odo["arrays"]["x"][row], odo["arrays"]["y"][row]
        assert s["pos_err"][k] == math.hypot(x - p[10 * row, 0], y - p[10 * row, 1]), k
    drone = {"meta": {"vehicle": "drone", "floor_tops": [0.0, 3.0, 6.0], "profile": {"dt": 0.05}},
             "arrays": {"t": np.array([0.0, 0.005]), "p": np.array([[0.0, 0.0, 5.94], [0.0, 0.0, 5.96]]),
                        "v": np.array([[3.0, 4.0, 1.0], [0.0, 0.0, -1.0]]),
                        "cam_pitch_up_deg": np.array([-30.0, 10.0])}}
    d = R.per_sample(drone, {"arrays": {"dist": np.array([0.0, 0.25])}, "meta": {}}, profiles.profile("drone",
                                                                                                    "browser"))
    d = d["arrays"]
    assert np.allclose(d["height"], [2.94, -0.04], rtol=0, atol=1e-12) and list(d["speed"]) == [5.0, 0.0]
    assert list(d["gimbal_deg"]) == [-30.0, 10.0] and list(d["path_len"]) == [0.0, 0.25]


def test_per_sweep_without_the_map():
    """A 2D sweep goes without the point map (the page posts it with toMap false): no map size, the obstacle kept."""
    prof = profiles.profile("robot", "device")
    pose = {"x": 0.0, "y": 0.0, "z": 0.6, "yaw": 0.0}
    pts = np.array([[2.0, 0.0, 1.0], [0.0, 1.0, 1.0]], np.float32)
    sweep = {"points_scene": pts, "hit": np.array([True, True]), "element": np.array([7, 8]), "cls": np.array([3, 4])}
    got = R.per_sweep(sweep, pose, 0.6, None, prof)
    assert got["returns"] == 2 and got["map_size"] is None and got["sector"] == 2
    assert abs(got["nearest_m"] - (1.0 - prof["radius"])) <= 1e-6
