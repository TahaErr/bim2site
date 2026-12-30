"""M4 Task 11: the point map and the obstacle sectors (pointmap.py), ports of lidar.js PointMap and sensors.js
sectorDistances checked against node, and the page's nearest-obstacle read-out."""
import math

import numpy as np

import pointmap as PM
from conftest import SPECIAL_NUMBERS, needs_node, run_node


def batches():
    rng = np.random.default_rng(4)
    out = []
    base = rng.uniform(-2.0, 2.0, (600, 3))
    for b in range(6):
        pts = np.vstack([base[rng.integers(0, 600, 300)] + rng.normal(0, 0.01, (300, 3)),
                         rng.uniform(-3.0, 3.0, (200, 3))]).astype(np.float32)
        pts[7] = np.nan if b == 2 else pts[7]
        ids = [int(v) for v in rng.integers(-5, 40, len(pts))] if b % 2 == 0 else None
        count = None if b < 4 else 450
        out.append({"points": [float(v) for v in pts.reshape(-1)], "ids": ids, "count": count})
    return out


@needs_node
def test_pointmap_matches_node(tmp_path):
    req = batches()
    wire = [dict(b, points=["NaN" if math.isnan(v) else v for v in b["points"]]) for b in req]
    resp = run_node("sensors_ref.mjs", {"fn": "pointMap", "voxel": 0.05, "capacity": 1000, "batches": wire},
                    tmp_path)["results"]
    pm = PM.PointMap(voxel=0.05, capacity=1000)
    taken = [pm.add(b["points"], b["ids"], b["count"]) for b in req]
    arr = pm.to_arrays()
    assert taken == resp["taken"] and pm.size == resp["size"] == 1000
    assert [float(v) for v in arr["points"].reshape(-1)] == resp["points"]
    assert [int(v) for v in arr["ids"]] == resp["ids"]
    pm.clear()
    assert pm.size == 0 and len(pm.to_arrays()["ids"]) == 0
    assert PM.PointMap().capacity == 800000


@needs_node
def test_sector_distances_match_node(tmp_path):
    rng = np.random.default_rng(8)
    cases = []
    for k in range(40):
        yaw = float(rng.uniform(-7, 7)) if k else 0.0
        pose = {"x": float(rng.uniform(-3, 3)), "y": float(rng.uniform(-3, 3)), "z": 0.6, "yaw": yaw}
        pts = []
        for j in range(16):                      # points on the half-sector boundaries of the body frame
            ang = yaw + (j + 0.5) * math.pi / 4 if k % 2 else yaw + j * math.pi / 8
            r = float(rng.uniform(0.2, 5.0))
            pts += [pose["x"] + r * math.cos(ang), pose["y"] + r * math.sin(ang), float(rng.uniform(0.0, 2.5))]
        pts += [float(v) for v in rng.uniform(-6, 6, 60)]
        pts = [float(np.float32(v)) for v in pts]        # the page's scan points are float32
        band = None if k % 3 == 0 else [0.65, 2.2]
        cases.append({"points": pts, "count": len(pts) // 3, "pose": pose, "n": 8, "zBand": band})
    nan_points = [1.0, 0.5, 0.5, "NaN", 1.0, 0.75, 2.0, "NaN", 0.75, 0.25, -1.25, "NaN"]  # x, y or z not a number
    for band in (None, [0.0, 2.0]):
        cases.append({"points": nan_points, "count": 4, "pose": {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.3}, "n": 8,
                      "zBand": band})
    for j in range(-4, 4):                       # exact half-sector ties, where Math.round and half-to-even differ
        yaw = -(j + 0.5) * math.pi / 4
        cases.append({"points": [0.75, 0.0, 0.5, 1.0, 0.0, 0.5, 2.0, 0.0, 0.5], "count": 3,
                      "pose": {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": yaw}, "n": 8, "zBand": None})
    resp = run_node("sensors_ref.mjs", {"fn": "sectorDistances", "cases": cases}, tmp_path)["results"]
    for case, want in zip(cases, resp):
        points = [SPECIAL_NUMBERS.get(v, v) if isinstance(v, str) else v for v in case["points"]]
        got = PM.sector_distances(points, case["count"], case["pose"], case["n"], case["zBand"])
        assert got == want, case


def test_nearest_obstacle_readout():
    pose = {"x": 1.0, "y": 2.0, "z": 0.0, "yaw": 0.5}
    far = [1.0 + 2.0 * math.cos(0.5), 2.0 + 2.0 * math.sin(0.5), 0.5]
    near_left = [1.0 + 0.2 * math.cos(0.5 + math.pi / 2), 2.0 + 0.2 * math.sin(0.5 + math.pi / 2), 0.5]
    high = [1.0 + 0.5 * math.cos(0.5), 2.0 + 0.5 * math.sin(0.5), 1.7]
    d, k = PM.nearest_obstacle(far + near_left + high, 3, pose, 0.0, 0.30)
    assert (d, k) == (0.0, 2)                             # 0.2 m inside the body's 0.30 m: clamped at 0
    d, k = PM.nearest_obstacle(far + high, 2, pose, 0.0, 0.333)
    assert k == 0 and abs(d - (2.0 - 0.333)) <= 1e-12
    level = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}
    assert PM.nearest_obstacle([-2.0, 0.0, 0.5, 2.0, 0.0, 0.5], 2, level, 0.0, 0.3) == (2.0 - 0.3, 0)   # a tie
    assert PM.nearest_obstacle([], 0, pose, 0.0, 0.3) == (math.inf, -1)
    assert PM.SECTOR_NAMES_TR[0] == "önde" and len(PM.SECTOR_NAMES_TR) == 8


def test_point_map_numpy_scalars():
    """A numpy scalar is a number, as JavaScript's Number() takes it."""
    pm = PM.PointMap(voxel=np.float32(0.1), capacity=np.int64(1000))
    assert pm.voxel == float(np.float32(0.1)) and pm.capacity == 1000
    pm = PM.PointMap(voxel=np.float64(0.2), capacity=np.float32(12.7))
    assert pm.voxel == 0.2 and pm.capacity == 12
    pm = PM.PointMap(voxel=np.float64("nan"), capacity=np.float64("inf"))
    assert pm.voxel == 0.05 and pm.capacity == 800000
