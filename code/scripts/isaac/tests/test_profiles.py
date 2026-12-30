"""M4 Task 2: the browser and device profiles of the robot and the drone and the sensors' values (profiles.py).

Every motion and sensor value of M4 comes from profiles.py, each with its source or its assumption mark (Global
Constraints). The device odometry's two derived values are pinned to their expressions here, and Task 9 pins the same
numbers again where it uses them.
"""
import math

import pytest

import camera
import profiles as PR
from conftest import loaded_on_import

G = 9.80665
DEG = math.pi / 180.0
B = 0.37559 * 1.5                                       # Clearpath's effective track of the Jackal


def leaves(value, prefix=""):
    """The dotted leaf keys of a nested dict, with their values (lists and tuples are leaves)."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(leaves(item, f"{prefix}.{key}" if prefix else key))
        return out
    return {prefix: value}


def test_names():
    assert PR.VEHICLES == ("robot", "drone") and PR.KINDS == ("browser", "device")
    for bad in (("robot", "real"), ("car", "browser"), ("drone", "")):
        with pytest.raises(ValueError):
            PR.profile(*bad)
        with pytest.raises(ValueError):
            PR.sources(*bad)


def test_profile_is_a_copy():
    p = PR.profile("robot", "device")
    p["wheel"]["radius"] = 1.0
    p["lidars"] = ()
    assert PR.profile("robot", "device")["wheel"]["radius"] == 0.098
    assert PR.profile("robot", "device")["lidars"] == ("vlp16", "lms111")


def test_profiles_match_design():
    rb = PR.profile("robot", "browser")
    assert (rb["vehicle"], rb["kind"], rb["radius"], rb["camera_height"], rb["camera_pitch"]) == (
        "robot", "browser", 0.30, 1.43, "level")
    assert (rb["v_max"], rb["w_max"], rb["a_max"], rb["alpha_max"], rb["dt"], rb["lookahead"]) == (
        0.5, 1.0, 0.5, 2.0, 0.05, 0.6)
    assert (rb["pitch_deg"], rb["pitch_rate_deg"], rb["step"], rb["wheel"]) == ((-40.0, 40.0), 45.0, "hold", None)
    assert rb["imu"] == {"model": "browser", "rate_hz": 10.0, "accel_sigma": 0.02, "gyro_sigma": 0.002}
    assert rb["odometry"] == {"model": "browser"}
    assert rb["lidars"] == ("ugv_3d", "ugv_2d") and rb["depth_camera"] is None
    assert rb["lidar_rigs"] == {"ugv_3d": {"rate_hz": 10.0, "mount": (0.1, 0.0, 0.75)},
                                "ugv_2d": {"rate_hz": 15.0, "mount": (0.3, 0.0, 0.25)}}

    rd = PR.profile("robot", "device")
    assert rd["body"] == {"length": 0.508, "width": 0.430, "height": 0.250, "mass_kg": 17.0, "payload_kg": 20.0,
                          "payload_rough_kg": 10.0}
    assert rd["radius"] == 0.5 * math.hypot(0.508, 0.430)
    assert (rd["camera_height"], rd["camera_pitch"], rd["step"]) == (1.43, "level", "ramp")
    assert (rd["v_max"], rd["w_max"], rd["a_max"], rd["alpha_max"], rd["dt"], rd["lookahead"]) == (
        0.5, 1.0, 0.5, 2.0, 0.05, 0.6)
    assert (rd["pitch_deg"], rd["pitch_rate_deg"]) == ((-40.0, 40.0), 45.0)
    assert rd["controller"] == {"v": 2.0, "w": 4.0, "a": 2.0, "alpha": 4.0}
    assert rd["wheel"] == {"separation": 0.37559, "multiplier": 1.5, "radius": 0.098}
    imu = rd["imu"]
    assert (imu["model"], imu["device"], imu["rate_hz"]) == ("device", "3DM-GX5-25", 200.0)
    assert imu["accel_nd"] == 25e-6 * G and imu["gyro_nd"] == 0.005 * DEG                  # SI on read
    assert imu["accel_bi"] == 0.04e-3 * G and imu["gyro_bi"] == 8.0 * DEG / 3600.0
    odo = rd["odometry"]
    assert (odo["model"], odo["platform_seed"], odo["scale_sigma"]) == ("device", 20261211, 0.01)
    assert odo["diameter_sigma"] == 0.004 * B / 0.5 and odo["kappa_m"] == 0.01 ** 2 * 0.05 * B ** 2 / (2 * 0.5)
    assert (odo["track_mean"], odo["track_robot_sigma"], odo["track_tour_sigma"], odo["track_clip"]) == (
        1.0, 0.05, 0.02, (0.85, 1.15))                     # the user's split of 11 Dec 2026
    assert "track_sigma" not in odo
    assert rd["lidars"] == ("vlp16", "lms111") and rd["depth_camera"] == "d455" and rd["battery_wh"] == 270.0
    assert rd["lidar_rigs"] == {"vlp16": {"rate_hz": 10.0, "mount": (0.1, 0.0, 0.75)},
                                "lms111": {"rate_hz": 25.0, "mount": (0.3, 0.0, 0.25)}}
    assert rd["mounts"] == {"imu": (0.0, 0.0, 0.15), "d455": (0.20, 0.0, 0.43), "d455_facing": "forward",
                            "mast": (0.0, 0.0), "mast_diameter": 0.04}

    db = PR.profile("drone", "browser")
    assert (db["radius"], db["v_h"], db["v_v"], db["a_h"], db["a_v"], db["yaw_rate_deg"]) == (
        0.35, 2.0, 1.0, 2.0, 1.5, 90.0)
    assert (db["gimbal_deg"], db["gimbal_rate_deg"], db["attitude"], db["flight_time_s"]) == (
        (-90.0, 30.0), 60.0, "level", None)
    assert db["imu"] == rb["imu"] and db["lidars"] == ("drone_3d",) and db["depth_camera"] is None
    assert db["lidar_rigs"] == {"drone_3d": {"rate_hz": 10.0, "mount": (0.0, 0.0, -0.12)}}

    dd = PR.profile("drone", "device")
    assert dd["cage"] == {"diameter": 0.480, "height": 0.380} and dd["radius"] == 0.24
    assert (dd["mass_kg"], dd["mtow_kg"], dd["v_h"], dd["v_v"], dd["a_h"], dd["a_v"]) == (2.412, 2.5, 1.5, 1.0, 2.0,
                                                                                           1.5)
    assert (dd["yaw_rate_deg"], dd["tilt_max_deg"], dd["flight_time_s"], dd["attitude"]) == (90.0, 15.0, 550.0, "flat")
    assert dd["thrust_per_weight_max"] == math.hypot(2.0, G + 1.5) / G
    assert (dd["gimbal_deg"], dd["gimbal_rate_deg"]) == ((-90.0, 30.0), 60.0)
    imu = dd["imu"]
    assert (imu["model"], imu["device"], imu["rate_hz"]) == ("device", "BMI088", 200.0)
    assert imu["accel_nd"] == 175e-6 * G and imu["gyro_nd"] == 0.014 * DEG
    assert imu["accel_bi"] == 30e-6 * G and imu["gyro_bi"] == 2.0 * DEG / 3600.0
    assert dd["mounts"] == {"imu": (0.0, 0.0, 0.0)} and dd["lidars"] == ("os0_32",) and dd["depth_camera"] is None
    assert dd["lidar_rigs"] == {"os0_32": {"rate_hz": 10.0, "mount": (-0.10, 0.0, 0.12)}}

    s = PR.SENSORS
    assert s["d455"] == {"width": 1280, "height": 720, "hfov_deg": 87.0, "vfov_deg": 58.0, "min_m": 0.52,
                         "max_m": 6.0, "rms_at_4m": 0.02, "baseline_m": 0.095}
    assert s["exposure"] == {"key": 0.18, "delta": 1e-6, "stops_below": 2.0, "stops_above": 12.737, "tau_s": 0.5,
                             "f_number": 2.0, "t_max_s": 1 / 30, "iso_base": 100.0, "iso_max": 3200.0}


def test_intrinsics_equal_camera():
    assert PR.SENSORS["camera"] == camera.INTRINSICS


def test_every_leaf_has_a_source():
    for vehicle in PR.VEHICLES:
        for kind in PR.KINDS:
            values, src = leaves(PR.profile(vehicle, kind)), PR.sources(vehicle, kind)
            assert set(src) == set(values), (vehicle, kind, set(src) ^ set(values))
            assert all(isinstance(text, str) and text.strip() for text in src.values()), (vehicle, kind)
    sensor_leaves = leaves(PR.SENSORS, "sensors")
    assert set(PR.SENSOR_SOURCES) == set(sensor_leaves), set(PR.SENSOR_SOURCES) ^ set(sensor_leaves)
    assert all(isinstance(text, str) and text.strip() for text in PR.SENSOR_SOURCES.values())
    every = set(sensor_leaves)
    for vehicle in PR.VEHICLES:
        for kind in PR.KINDS:
            every |= {f"{vehicle}.{kind}.{key}" for key in leaves(PR.profile(vehicle, kind))}
    assert PR.ASSUMPTIONS and PR.ASSUMPTIONS <= every, sorted(PR.ASSUMPTIONS - every)
    for key in ("robot.device.odometry.platform_seed", "robot.device.odometry.scale_sigma",
                "robot.device.odometry.diameter_sigma", "robot.device.odometry.kappa_m",
                "robot.device.odometry.track_mean", "robot.device.odometry.track_robot_sigma",
                "robot.device.odometry.track_tour_sigma", "robot.device.odometry.track_clip",
                "robot.device.camera_height", "robot.device.camera_pitch", "robot.device.radius",
                "drone.device.tilt_max_deg",
                "drone.device.imu.accel_bi", "drone.device.imu.gyro_bi", "robot.device.mounts.d455",
                "robot.device.lidar_rigs.vlp16.mount", "drone.device.lidar_rigs.os0_32.mount"):
        assert key in PR.ASSUMPTIONS, key
    for key in ("robot.device.wheel.separation", "robot.device.body.mass_kg", "drone.device.mass_kg",
                "sensors.exposure.key", "robot.browser.v_max", "sensors.camera.fx"):
        assert key not in PR.ASSUMPTIONS, key
    for row in PR.PAYLOAD:
        assert set(row) == {"vehicle", "item", "mass_kg", "power_w", "source", "assumption"} and row["source"]


def test_device_within_vehicle_limits():
    rd = PR.profile("robot", "device")
    for mine, theirs in (("v_max", "v"), ("w_max", "w"), ("a_max", "a"), ("alpha_max", "alpha")):
        assert rd[mine] <= rd["controller"][theirs]
    dd = PR.profile("drone", "device")
    assert dd["v_h"] <= 1.5 and dd["v_v"] <= 1.3
    assert math.atan(dd["a_h"] / G) <= dd["tilt_max_deg"] * DEG


def test_payload_within_limits():
    robot = PR.payload_check("robot")
    assert robot["limit_kg"] == 10.0 and robot["power_limit_w"] == 60.0
    assert robot["mass_kg"] <= 10.0 and robot["power_w"] <= 60.0 and robot["within"]
    assert robot["mass_kg"] == pytest.approx(0.83 + 1.1 + 0.1 + 0.1 + 2.0 + 0.3 + 1.0)
    assert robot["power_w"] == pytest.approx(8.0 + 8.0 + 3.5 + 1.0 + 0.0 + 3.0 + 25.0)
    drone = PR.payload_check("drone")
    assert drone["mass_kg"] == 2.412 and drone["limit_kg"] == 2.5 and drone["within"]
    with pytest.raises(ValueError):
        PR.payload_check("car")


def test_mounts_fit():
    assert PR.mount_check("robot") == [] and PR.mount_check("drone") == []
    moved = PR.profile("robot", "device")
    moved["lidar_rigs"]["lms111"]["mount"] = (0.0, 0.0, 0.5)              # into the mast
    problems = PR.mount_check("robot", moved)
    assert problems and any("lms111" in p and "mast" in p for p in problems)
    clash = PR.profile("robot", "device")
    clash["mounts"]["d455"] = (0.3, 0.0, 0.25)                             # inside the LMS111's housing
    assert any("d455" in p and "lms111" in p for p in PR.mount_check("robot", clash))
    outside = PR.profile("robot", "device")
    outside["mounts"]["imu"] = (0.6, 0.0, 0.15)                            # outside the body, on no bracket
    assert any("imu" in p and "outside" in p for p in PR.mount_check("robot", outside))
    with pytest.raises(ValueError):
        PR.mount_check("car")


def test_require_browser():
    p = PR.profile("robot", "browser")
    assert PR.require_browser(p) is p
    for vehicle in PR.VEHICLES:
        with pytest.raises(ValueError):
            PR.require_browser(PR.profile(vehicle, "device"))


def test_profiles_import_light():
    assert loaded_on_import("profiles", ["numpy", "pxr", "isaacsim", "camera", "paths"]) == []


def test_gravity_and_value():
    assert PR.profile("robot", "browser")["gravity"] == PR.profile("drone", "browser")["gravity"] == 9.81
    assert PR.profile("robot", "device")["gravity"] == PR.profile("drone", "device")["gravity"] == G
    assert PR.value("robot.device.odometry.kappa_m") == 0.01 ** 2 * 0.05 * B ** 2 / (2 * 0.5)
    assert PR.value("sensors.d455.width") == 1280 and PR.value("drone.device.lidar_rigs.os0_32.mount") == (-0.10, 0.0,
                                                                                                         0.12)
    for key in PR.ASSUMPTIONS:
        PR.value(key)                                  # every assumption names a leaf with a value
    for bad in ("robot.device", "robot.device.imu", "car.device.x", "sensors.nothing", "robot.device.nothing"):
        with pytest.raises(KeyError):
            PR.value(bad)


def _d455_rays(step: int = 8):
    """The D455's depth rays in the body frame (x forward, y left, z up), one every step pixels."""
    import numpy as np
    import depth_cam
    k = depth_cam.intrinsics(PR.SENSORS["d455"])
    u, v = np.meshgrid(np.arange(0, k["width"], step) + 0.5, np.arange(0, k["height"], step) + 0.5)
    d = np.stack([np.ones(u.size), -(u.ravel() - k["cx"]) / k["fx"], -(v.ravel() - k["cy"]) / k["fy"]], axis=1)
    return d / np.linalg.norm(d, axis=1)[:, None]


def _rays_meet_box(origin, d, box, far):
    import numpy as np
    lo, hi = np.array([b[0] for b in box]), np.array([b[1] for b in box])
    dd = np.where(d == 0.0, 1e-12, d)
    t1, t2 = (lo - origin) / dd, (hi - origin) / dd
    near, leave = np.minimum(t1, t2).max(axis=1), np.maximum(t1, t2).min(axis=1)
    return (leave >= np.maximum(near, 0.0)) & (near <= far)


def test_d455_view_is_clear():
    """No depth ray of the D455, from its front face to its far limit, meets another housing, the camera mast or the
    body: the final review of M4 found the D455 at (0.20, 0, 0.30) looking into the back of the LMS111's housing,
    36 mm ahead of it, which mount_check's overlap test cannot see."""
    import numpy as np
    p = PR.profile("robot", "device")
    housings = PR.SENSORS["housings"]
    half = PR._half_extents(housings["d455"], p["mounts"]["d455_facing"] == "forward")
    origin = np.asarray(p["mounts"]["d455"], float) + np.array([half[0], 0.0, 0.0])
    boxes = {name: PR._box(rig["mount"], PR._half_extents(housings[name])) for name, rig in p["lidar_rigs"].items()}
    mx, my = p["mounts"]["mast"]
    r = p["mounts"]["mast_diameter"] / 2
    boxes["mast"] = ((mx - r, mx + r), (my - r, my + r), (p["body"]["height"], p["camera_height"]))
    b = p["body"]
    boxes["body"] = ((-b["length"] / 2, b["length"] / 2), (-b["width"] / 2, b["width"] / 2), (0.0, b["height"]))
    d = _d455_rays()
    far = float(PR.SENSORS["d455"]["max_m"])
    met = {name: int(_rays_meet_box(origin, d, box, far).sum()) for name, box in boxes.items()}
    assert not any(met.values()), met
