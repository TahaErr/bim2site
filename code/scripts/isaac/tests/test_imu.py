"""M4 Task 8: the IMU (imu.py): the browser's imuFrom and gaussian ported bit for bit (checked against lidar.js in
node), the device IMU's exact specific force and body rates at its mount, its white noise and bias walk, and the
records."""
import copy
import math

import numpy as np
import pytest

import imu as I
import jsnum
import profiles
import trajectory as T
from conftest import M4_FROZEN_PREFIXES, needs_node, run_node
from test_trajectory import drone_content, robot_content

G = 9.81


def scripted_calls():
    """Pose pairs with and without velocities, the near-pi and near-zero branches of logRotation, and dt 0, NaN and
    0.1, each with a noise setting (None the default, False none, or sigmas)."""
    rng = np.random.default_rng(11)
    calls = []

    def pose(x=0.0, y=0.0, z=0.0, yaw=0.0, pitch=0.0, roll=0.0, v=None, psi=False):
        p = {"x": x, "y": y, "z": z, ("psi" if psi else "yaw"): yaw, "pitch": pitch, "roll": roll}
        if v is not None:
            p["vx"], p["vy"], p["vz"] = v
        return p

    calls.append([pose(), pose(), 0.1, None])
    calls.append([pose(yaw=0.0), pose(yaw=math.pi), 0.1, False])                  # near pi
    calls.append([pose(yaw=0.3), pose(yaw=0.3 + math.pi), 0.1, None])
    calls.append([pose(pitch=0.2), pose(pitch=0.2 + 1e-12), 0.1, None])           # near zero
    calls.append([pose(yaw=1.0), pose(yaw=1.2), 0, None])
    calls.append([pose(yaw=1.0), pose(yaw=1.2), "NaN", None])
    calls.append([pose(v=(1.0, 0.0, 0.0)), pose(x=0.1, v=(1.2, 0.1, 0.0)), 0.1, None])
    calls.append([pose(), pose(x=0.1, v=(1.2, 0.1, 0.3)), 0.1, {"accelSigma": 0.05, "gyroSigma": 0}])
    calls.append([pose(v=(0.5, 0.5, 0.0)), pose(x=0.04, y=0.06), 0.1, None])
    calls.append([pose(psi=True, yaw=2.0), pose(psi=True, yaw=2.1, v=(0.3, 0.2, 0.0)), 0.05, None])
    for _ in range(40):
        a = pose(*rng.uniform(-5, 5, 3), *rng.uniform(-3.2, 3.2, 3), v=tuple(rng.uniform(-2, 2, 3)))
        b = pose(*rng.uniform(-5, 5, 3), *rng.uniform(-3.2, 3.2, 3),
                 v=tuple(rng.uniform(-2, 2, 3)) if rng.random() < 0.7 else None)
        calls.append([a, b, float(rng.choice([0.1, 0.05, 0.016, 0.25])), None if rng.random() < 0.8 else False])
    return calls


@needs_node
def test_imu_browser_matches_node(tmp_path):
    calls = scripted_calls()
    resp = run_node("sensors_ref.mjs", {"fn": "imuFrom", "seed": 20261140, "calls": calls}, tmp_path)
    assert {k: resp[k][:16] for k in ("lidar_sha256", "sensors_sha256", "three_sha256")} == \
        {k: M4_FROZEN_PREFIXES[k] for k in ("lidar_sha256", "sensors_sha256", "three_sha256")}
    rng = jsnum.mulberry32(20261140)
    for (prev, cur, dt, noise), want in zip(calls, resp["results"]):
        got = I.imu_from(prev, cur, dt, rng, noise)
        assert got["accel"] == want["accel"] and got["gyro"] == want["gyro"], (prev, cur, dt)


@needs_node
def test_gaussian_spares_match_node(tmp_path):
    order = [0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1] * 5
    resp = run_node("sensors_ref.mjs", {"fn": "gaussian", "seeds": [7, 20261129], "order": order}, tmp_path)
    gens = [jsnum.mulberry32(7), jsnum.mulberry32(20261129)]
    got = [I.Gaussian.of(gens[i])() for i in order]
    assert got == resp["results"]
    consts = run_node("sensors_ref.mjs", {"fn": "constants"}, tmp_path)["results"]
    assert consts == {"GRAVITY": I.GRAVITY, "IMU_NOISE": I.IMU_NOISE}


def test_imu_signs():
    rest = I.imu_from({"yaw": 0.4}, {"yaw": 0.4}, 0.1, None, False)
    assert rest["accel"] == [0.0, 0.0, G] and rest["gyro"] == [0.0, 0.0, 0.0]
    assert I.imu_from({"yaw": 0.0}, {"yaw": 0.1}, 0.1, None, False)["gyro"][2] > 0
    assert I.imu_from({"pitch": 0.0}, {"pitch": 0.1}, 0.1, None, False)["gyro"][1] < 0
    assert I.imu_from({"roll": 0.0}, {"roll": 0.1}, 0.1, None, False)["gyro"][0] > 0
    r = I.rotation_matrix(0.3, 0.2, 0.1)
    assert len(r) == 9 and abs(r[6] - math.sin(0.2)) <= 1e-15


def log_so3(r):
    c = min(1.0, max(-1.0, (np.trace(r) - 1.0) / 2.0))
    th = math.acos(c)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2.0
    return w if th < 1e-12 else w * th / math.sin(th)


def differences(content, prof, t, h=1e-4):
    """The specific force and body rates at the IMU mount by central differences of trajectory.evaluate."""
    mount = np.asarray(prof["mounts"]["imu"], float)
    rows = [T.evaluate(content, t + d) for d in (-h, 0.0, h)]
    rs = [T._matrix(r["q"]) for r in rows]
    pos = [r["p"] + rr @ mount for r, rr in zip(rows, rs)]
    acc = (pos[2] - 2 * pos[1] + pos[0]) / (h * h)
    f_b = rs[1].T @ (acc + np.array([0.0, 0.0, prof["gravity"]]))
    return f_b, log_so3(rs[0].T @ rs[2]) / (2 * h)


def test_device_imu_matches_differences():
    rp = profiles.profile("robot", "device")
    rc = robot_content()
    times = [i * 0.05 + 0.025 for i in range(0, 1200, 37)]
    accel, gyro = I.device_exact(rc, rp, times)
    for k, t in enumerate(times):
        f_b, w_b = differences(rc, rp, t)
        assert np.abs(accel[k] - f_b).max() <= 1e-3 and np.abs(gyro[k] - w_b).max() <= 1e-4, t
    off = copy.deepcopy(rp)                         # a mount off the turning axis: the lever-arm terms count
    off["mounts"]["imu"] = (0.25, -0.12, 0.15)
    accel, gyro = I.device_exact(rc, off, times)
    for k, t in enumerate(times):
        f_b, w_b = differences(rc, off, t)
        assert np.abs(accel[k] - f_b).max() <= 1e-3 and np.abs(gyro[k] - w_b).max() <= 1e-4, ("off axis", t)
    dp = profiles.profile("drone", "device")
    dc = drone_content()
    dur = dc["meta"]["duration_s"]
    times = list(np.linspace(0.01, dur - 0.01, 25))
    accel, gyro = I.device_exact(dc, dp, times)
    for k, t in enumerate(times):
        f_b, w_b = differences(dc, dp, float(t))
        assert np.abs(accel[k] - f_b).max() <= 1e-3 and np.abs(gyro[k] - w_b).max() <= 1e-4, t


def test_device_noise_statistics():
    for vehicle in ("robot", "drone"):
        imu = profiles.profile(vehicle, "device")["imu"]
        for nd, bi in ((imu["accel_nd"], imu["accel_bi"]), (imu["gyro_nd"], imu["gyro_bi"])):
            rng = np.random.default_rng([5, 0 if vehicle == "robot" else 1])
            noise, _ = I.device_noise(int(2 * 3600 * 200), 200.0, nd, bi, rng)
            adev = I.allan_deviation(noise, 1.0 / 200.0, [0.05])[0]
            assert np.all(np.abs(adev * math.sqrt(0.05) / nd - 1.0) <= 0.10), (vehicle, adev, nd)
            tau = 2.0 * nd * nd / (bi * bi)
            n = int(math.ceil(100 * tau * 10.0))
            slow, _ = I.device_noise(n, 10.0, nd, bi, np.random.default_rng([6, 0 if vehicle == "robot" else 1]))
            floor = math.sqrt(np.mean(I.allan_deviation(slow, 0.1, [tau])[0] ** 2))
            assert abs(floor / bi - 1.0) <= 0.10, (vehicle, floor, bi)


def test_bias_walk_starts_at_zero():
    rec = I.device_record(drone_content(), profiles.profile("drone", "device"), 99)
    assert np.all(rec["arrays"]["bias_accel"][0] == 0.0) and np.all(rec["arrays"]["bias_gyro"][0] == 0.0)
    assert np.any(rec["arrays"]["bias_gyro"][-1] != 0.0)


def test_imu_record_layout():
    content = robot_content("browser")
    b = I.browser_record(content, 4242)
    assert set(b) == {"arrays", "meta"} and set(b["arrays"]) == {"t", "accel", "gyro"}
    assert b["meta"] == {"seed_root": "imu_browser", "seed": 4242}
    n = len(b["arrays"]["t"])
    assert b["arrays"]["accel"].shape == (n, 3) and b["arrays"]["gyro"].shape == (n, 3)
    np.testing.assert_array_equal(b["arrays"]["t"], np.arange(1, n + 1) / 10.0)
    d = I.device_record(robot_content(), profiles.profile("robot", "device"), 4242)
    assert set(d["arrays"]) == {"t", "accel", "gyro", "bias_accel", "bias_gyro"}
    assert d["meta"] == {"seed_root": "imu_device", "seed": [jsnum.seed_for(4242, "imu_device")]}
    rate = profiles.profile("robot", "device")["imu"]["rate_hz"]
    np.testing.assert_array_equal(d["arrays"]["t"], np.arange(len(d["arrays"]["t"])) / rate)


def test_imu_repeats():
    content = drone_content()
    prof = profiles.profile("drone", "device")
    for rec in ((I.device_record(content, prof, 5), I.device_record(content, prof, 5)),
                (I.browser_record(content, 5), I.browser_record(content, 5))):
        for key in rec[0]["arrays"]:
            np.testing.assert_array_equal(rec[0]["arrays"][key], rec[1]["arrays"][key])
    other = I.device_record(content, prof, 6)
    assert np.any(other["arrays"]["accel"] != I.device_record(content, prof, 5)["arrays"]["accel"])


def test_browser_record_reads_previous_command():
    # the first reading (t = 0.1 s, the start of step 2) takes the command of step 1 as the robot's speed and 0 at
    # t = 0, as robot.py logs them (pre-flight ruling M8); it equals imuFrom of those two poses on a fresh stream
    content = robot_content("browser")
    rec = I.browser_record(content, 31)
    cmd = content["arrays"]["cmd"]
    rows = [T.evaluate(content, t) for t in (0.0, 0.1)]
    poses = []
    for row, v in zip(rows, (0.0, float(cmd[1, 0]))):
        psi = row["psi"]
        poses.append({"x": float(row["p"][0]), "y": float(row["p"][1]), "z": float(row["p"][2]), "yaw": psi,
                      "pitch": 0.0, "roll": 0.0, "vx": v * jsnum.js_cos(psi), "vy": v * jsnum.js_sin(psi), "vz": 0.0})
    want = I.imu_from(poses[0], poses[1], 0.1, jsnum.mulberry32(31))
    assert list(rec["arrays"]["accel"][0]) == want["accel"] and list(rec["arrays"]["gyro"][0]) == want["gyro"]
