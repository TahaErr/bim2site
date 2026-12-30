"""M4 Task 7: trajectory files (trajectory.py, traj_read.py): samples at 200 Hz, the exact form, camera samples, LiDAR
sweep poses, the files and their guarded reader."""
import copy
import gc
import math
import os

import numpy as np
import pytest

import camera
import drone_tour as D
import ground_tour as GT
import paths as P
import profiles
import traj_read as TR
import trajectory as T
from conftest import import_closure, loaded_on_import
from test_ground_tour import device_case

DRONE = profiles.profile("drone", "device")
POSES = [{"x": 0.0, "y": 0.0, "z": 4.5, "h": None, "yaw_deg": 30.0, "pitch_deg": 20.0, "roll_deg": 0.0},
         {"x": 6.0, "y": 3.0, "z": 5.0, "h": None, "yaw_deg": -150.0, "pitch_deg": 45.0, "roll_deg": 0.0},
         {"x": 2.0, "y": 8.0, "z": 4.0, "h": None, "yaw_deg": 95.5, "pitch_deg": -10.0, "roll_deg": 0.0}]
ROW_KEYS = ("t", "p", "q", "v", "a", "omega_b", "cam_p", "cam_q", "cam_pitch_up_deg", "storey", "crop_pose")


class FlatWorld:
    """A stand-in world: three storeys, each with one square floor slab."""

    def __init__(self):
        self.storeys = [{"floor_top": 0.0}, {"floor_top": 3.0}, {"floor_top": 6.0}]
        self.ring = [(-50.0, -50.0), (50.0, -50.0), (50.0, 50.0), (-50.0, 50.0)]

    def floor_top(self, k):
        return self.storeys[k]["floor_top"]

    def floor_slabs(self, k):
        return [(self.ring, [[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)]])] if k == 1 else [(self.ring, [])]


def robot_content(kind="device", sampling=None, prof=None):
    grid, start, goals, seed = device_case()
    prof = prof or profiles.profile("robot", kind)
    res = GT.run_ground_tour(grid, start, goals, seed, prof)
    meta = {"tour": "test_robot", "seed": seed, "inputs": {"scene": "0" * 64}, "dataset": "synthetic", "draw": "d0"}
    return T.from_ground(res, tuple(res["start"]), prof, meta, FlatWorld(), 1, sampling)


def drone_content(sampling=None, prof=DRONE, poses=POSES):
    legs, gimbals = [], []
    for a, b in zip(poses, poses[1:]):
        pa, pb = (a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"])
        p0, p1 = -a["pitch_deg"], -b["pitch_deg"]
        raw = D.min_snap_leg([pa, pb], math.radians(a["yaw_deg"]), math.radians(b["yaw_deg"]),
                             D.allocate_times([pa, pb], prof))
        legs.append(D.feasible(raw, prof, p1 - p0))
        gimbals.append((p0, p1))
    flights = D.split_flights([leg.duration for leg in legs], prof["flight_time_s"])
    meta = {"tour": "test_drone", "seed": 7, "inputs": {"dataset": "1" * 64}, "dataset": "synthetic", "draw": "d0",
            "goals": [{"pose": dict(p)} for p in poses]}
    return T.from_drone(legs, gimbals, flights, prof, meta, FlatWorld(), sampling)


def matrix_of(cam_p, cam_q):
    """The USD camera matrix built from camera_link's position and quaternion (x forward, y left, z up)."""
    w, x, y, z = cam_q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = -r[:, 1], r[:, 2], -r[:, 0], cam_p
    return m


@pytest.fixture
def out(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    return tmp_path / "out" / "m4" / "trajectories"


def test_file_bytes_repeat():
    assert T.content_bytes(robot_content()) == T.content_bytes(robot_content())
    assert T.content_bytes(drone_content()) == T.content_bytes(drone_content())


def test_pose_conventions():
    c = robot_content()
    a = c["arrays"]
    top = c["meta"]["floor_tops"][1]
    samples = TR.camera_samples(c)
    assert samples
    for s in samples:
        row = T.evaluate(c, s["t"])
        psi = 2.0 * math.atan2(row["q"][3], row["q"][0])
        pose = s["pose"]
        assert abs(((pose["yaw_deg"] - math.degrees(psi)) + 180.0) % 360.0 - 180.0) <= 1e-9
        assert pose["pitch_deg"] == 0.0 and pose["roll_deg"] == 0.0 and pose["z"] == top + 1.43 and pose["h"] == 1.43
        assert np.abs(camera.usd_camera_matrix(pose) - matrix_of(row["cam_p"], row["cam_q"])).max() <= 1e-12
    assert np.all(a["p"][:, 2] == top) and np.all(a["storey"] == 1)
    d455 = TR.d455_samples(c)
    assert [s["t"] for s in d455] == [s["t"] for s in samples]
    mx, my, mz = profiles.profile("robot", "device")["mounts"]["d455"]      # (0.20, 0, 0.43) since the final review
    assert my == 0.0
    for s in d455:
        row = T.evaluate(c, s["t"])
        psi = 2.0 * math.atan2(row["q"][3], row["q"][0])
        want = (row["p"][0] + mx * math.cos(psi), row["p"][1] + mx * math.sin(psi), top + mz)
        assert np.abs(np.array([s["pose"][k] for k in ("x", "y", "z")]) - want).max() <= 1e-12
        assert s["pose"]["pitch_deg"] == 0.0 and s["pose"]["roll_deg"] == 0.0
    assert TR.d455_samples(robot_content("browser")) == []
    d = drone_content()
    goal_times = [g["arrival_t"] for g in d["meta"]["goals"]]
    for s in TR.camera_samples(d):
        row = T.evaluate(d, s["t"])
        if s["t"] in goal_times:                       # a stored pose, copied unchanged
            assert s["pose"] == POSES[goal_times.index(s["t"])]
        else:
            r = D.camera_rotation(math.radians(s["pose"]["yaw_deg"]), -math.radians(s["pose"]["pitch_deg"]))
            assert np.abs(matrix_of(row["cam_p"], row["cam_q"])[:3, :3]
                          - matrix_of(row["cam_p"], T.quaternion(r))[:3, :3]).max() <= 1e-12
            assert s["pose"]["pitch_deg"] == -row["cam_pitch_up_deg"] and s["pose"]["h"] is None
        assert np.abs(camera.usd_camera_matrix(s["pose"]) - matrix_of(row["cam_p"], row["cam_q"])).max() <= 1e-12
    assert np.all(np.isnan(d["arrays"]["crop_pose"][:, 3]))


def test_never_overwrites(out):
    c = robot_content()
    npz, js = T.write("tour_a", c)
    assert os.path.basename(npz) == "tour_a.npz" and os.path.basename(js) == "tour_a.json"
    with pytest.raises(FileExistsError, match="rename .* first"):
        T.write("tour_a", c)
    os.remove(npz)                                   # a leftover json alone also stops the write
    with pytest.raises(FileExistsError, match="rename .* first"):
        T.write("tour_a", c)
    with pytest.raises(ValueError):
        T.write("../tour_b", c)


def test_read_refuses_changed_arrays(out):
    c = drone_content()
    npz, js = T.write("tour_c", c)
    back = TR.read("tour_c")
    assert back["meta"] == P.decode_json(P.json_bytes(c["meta"]), "x")
    for key, arr in c["arrays"].items():
        np.testing.assert_array_equal(back["arrays"][key], arr)
    with open(npz, "r+b") as f:
        f.seek(-40, os.SEEK_END)
        f.write(b"\0" * 8)
    with pytest.raises(ValueError, match="tour_c.npz"):
        TR.read("tour_c")
    npz2, js2 = T.write("tour_d", c)
    with open(js2, "rb") as f:
        text = f.read().replace(TR.FORMAT.encode(), b"m4-trajectory-0")
    with open(js2, "wb") as f:
        f.write(text)
    with pytest.raises(ValueError, match="tour_d.json"):
        TR.read("tour_d")


def check_rows(content, idx):
    a = content["arrays"]
    keys = ROW_KEYS + (("cmd",) if "cmd" in a else ()) + (("wheel",) if "wheel" in a else ())
    for k in idx:
        row = T.evaluate(content, float(a["t"][k]))
        assert set(row) >= set(keys)
        for key in keys:
            if key == "cmd":
                continue
            got, want = np.asarray(row[key]), a[key][k]
            np.testing.assert_array_equal(got, want, err_msg=f"{key} at {k}")


def test_evaluate_matches_samples(out):
    for c in (robot_content(), robot_content("browser"), drone_content()):
        n = len(c["arrays"]["t"])
        idx = sorted({0, 1, 9, 10, 11, n // 3, n // 2, n - 2, n - 1})
        check_rows(c, idx)
        assert np.all(c["arrays"]["t"] == np.arange(n) / 200.0)
    c = robot_content()
    T.write("tour_e", c)
    check_rows(TR.read("tour_e"), [0, 5, 100, len(c["arrays"]["t"]) - 1])


def test_camera_samples_at_goals():
    for c in (robot_content(), drone_content()):
        times = [s["t"] for s in TR.camera_samples(c)]
        assert times == sorted(set(times))
        arrivals = [g["arrival_t"] for g in c["meta"]["goals"] if g.get("arrival_t") is not None]
        assert arrivals and set(arrivals) <= set(times)


def lidar_profile():
    prof = copy.deepcopy(DRONE)
    prof["lidar_rigs"] = {"a": {"rate_hz": 10.0, "mount": (0.0, 0.0, 0.1)},
                          "b": {"rate_hz": 15.0, "mount": (0.1, 0.0, 0.0)},
                          "c": {"rate_hz": 25.0, "mount": (0.0, -0.1, 0.0)}}
    return prof


def test_sampling_parameters():
    prof = lidar_profile()
    c = drone_content({"camera_hz": 5, "lidar_window_s": 2.05}, prof)
    end = float(c["meta"]["duration_s"])
    assert end > 2.05
    assert c["meta"]["sampling"] == {"camera_hz": 5, "lidar_window_s": 2.05}
    arrivals = [g["arrival_t"] for g in c["meta"]["goals"]]
    want = sorted(set(arrivals) | {k / 5 for k in range(int(end * 5) + 1) if k / 5 <= end
                                   and all(abs(k / 5 - g) > 1e-9 for g in arrivals)})
    assert [s["t"] for s in TR.camera_samples(c)] == want
    counts = {name: len(TR.sweep_poses(c, name)) for name in ("a", "b", "c")}
    assert counts == {"a": 20, "b": 30, "c": 51}
    for name, rate in (("a", 10.0), ("b", 15.0), ("c", 25.0)):
        for i, sw in enumerate(TR.sweep_poses(c, name)):
            assert (sw["t0"], sw["t1"]) == (i / rate, (i + 1) / rate)
            pz = sw["poses"]
            assert pz.shape[1] == 8 and pz[0, 0] == sw["t0"] and pz[-1, 0] == sw["t1"]
            inner = pz[1:-1, 0]
            assert np.all((inner > sw["t0"]) & (inner < sw["t1"]))
            np.testing.assert_array_equal(inner, np.round(inner * 200.0) / 200.0)
    every = drone_content({"camera_hz": 5, "lidar_window_s": None}, prof)
    for name, rate in (("a", 10.0), ("b", 15.0), ("c", 25.0)):
        n = len(TR.sweep_poses(every, name))
        assert n / rate <= end and (n + 1) / rate > end
    short = drone_content({"camera_hz": 5, "lidar_window_s": 1e6}, prof, POSES[:2])
    end2 = float(short["meta"]["duration_s"])
    n = len(TR.sweep_poses(short, "a"))
    assert n / 10.0 <= end2 and (n + 1) / 10.0 > end2
    assert drone_content(None)["meta"]["sampling"] == T.SAMPLING_CHECK
    for bad in ({"camera_hz": 0, "lidar_window_s": 30.0}, {"camera_hz": -1, "lidar_window_s": 30.0},
                {"camera_hz": math.inf, "lidar_window_s": 30.0}, {"camera_hz": math.nan, "lidar_window_s": 30.0},
                {"camera_hz": 1.0, "lidar_window_s": 0}, {"camera_hz": 1.0, "lidar_window_s": math.inf},
                {"camera_hz": 1.0}, {"camera_hz": 1.0, "lidar_window_s": 30.0, "other": 1}):
        with pytest.raises(ValueError):
            drone_content(bad, prof, POSES[:2])


def test_camera_times_merge():
    goals = [12 * 0.05, 6 * 0.05]
    for hz in (5.0, 20.0):
        times = T.camera_times(goals, 1.0, hz)
        for g in goals:
            assert times.count(g) == 1
        assert all(b - a > 1e-9 for a, b in zip(times, times[1:]))
        assert times[0] == 0.0 and times[-1] == 1.0


def test_traj_read_imports_light():
    assert loaded_on_import("traj_read", ["ground_tour", "drone_tour", "collision", "states", "parts", "clutter",
                                          "frozen", "camera", "pxr"]) == []


def test_trajectory_code_files():
    assert set(T.CODE_FILES) == import_closure("trajectory.py")
    assert set(P.code_hashes(*T.CODE_FILES)) == set(T.CODE_FILES)


def test_evaluate_cache_frees_and_follows_meta():
    """A content's cached context goes when the content goes, and a content with the same arrays and another meta
    gets its own context."""
    gc.collect()
    before = len(T._CACHE)
    c = robot_content("device")
    T.evaluate(c, 1.0)
    shifted = {"arrays": c["arrays"], "meta": copy.deepcopy(c["meta"])}
    shifted["meta"]["start"] = [c["meta"]["start"][0] + 1.0, *c["meta"]["start"][1:]]
    a, b = T.evaluate(c, 2.0), T.evaluate(shifted, 2.0)
    assert b["p"][0] == pytest.approx(a["p"][0] + 1.0, abs=1e-9) and b["p"][1] == pytest.approx(a["p"][1], abs=1e-9)
    d = drone_content()
    T.evaluate(d, 1.0)
    del c, shifted, d, a, b
    gc.collect()
    assert len(T._CACHE) == before


def test_tour_without_commands():
    """A robot tour that logs no command (no goal given) is one sample at the start, with a zero command."""
    grid, start, goals, seed = device_case()
    prof = profiles.profile("robot", "device")
    res = GT.run_ground_tour(grid, start, [], seed, prof)
    assert len(res["commands"]) == 0
    meta = {"tour": "test_robot", "seed": seed, "inputs": {"scene": "0" * 64}, "dataset": "synthetic", "draw": "d0"}
    c = T.from_ground(res, tuple(res["start"]), prof, meta, FlatWorld(), 1)
    assert c["meta"]["duration_s"] == 0.0 and len(c["arrays"]["t"]) == 1
    row = T.evaluate(c, 0.0)
    assert list(row["p"][:2]) == [float(start[0]), float(start[1])] and list(row["cmd"]) == [0.0, 0.0]
