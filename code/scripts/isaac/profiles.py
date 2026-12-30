"""The browser and device profiles of M4's robot and drone and the values of their sensors (M4 Task 2).

Every motion and sensor value of M4 comes from here, each with its source or its assumption mark (M4 design sections
8.2 to 8.8, 8.11 and 11; the M4 plan's calls 2 and 3). The browser profile holds the browser simulator's own values
(vehicles.js, robot.py, lidar.js, sensors.js) and serves the carry-over checks; the device profile holds the values of
the Clearpath Jackal and the Flyability Elios 3 and serves the data. Lengths are in metres, times in seconds, masses in
kilograms, powers in watts and angles in degrees where the key says so; the IMU noise values are in SI units
(m/s^2/sqrt(Hz), rad/s/sqrt(Hz), m/s^2, rad/s), converted from the data sheets' units by the expressions below.

Interface:
    VEHICLES = ('robot', 'drone'); KINDS = ('browser', 'device')
    profile(vehicle: str, kind: str) -> dict
        a deep copy of the profile, with 'vehicle' and 'kind' among its keys; ValueError for an unknown pair.
    sources(vehicle: str, kind: str) -> dict[str, str]
        every dotted leaf key of the profile (as 'imu.rate_hz') mapped to its source text.
    ASSUMPTIONS: frozenset[str]
        the dotted keys marked as assumptions, as '<vehicle>.<kind>.<leaf>' and 'sensors.<leaf>'.
    SENSORS: dict
        'camera' (camera.INTRINSICS, copied), 'd455', 'exposure' and 'housings' (the sizes of the mount check).
    SENSOR_SOURCES: dict[str, str]
        every dotted leaf of SENSORS, as 'sensors.d455.width', mapped to its source text.
    PAYLOAD: tuple[dict, ...]
        rows {vehicle, item, mass_kg, power_w, source, assumption} of the design's section 8.11 and the plan's Task 2.
    payload_check(vehicle: str) -> dict
        {mass_kg, power_w, limit_kg, power_limit_w, within}; ValueError for an unknown vehicle.
    mount_check(vehicle: str, prof: dict | None = None) -> list[str]
        the problems of the device profile's housings (or of prof): a housing that overlaps another housing or the
        mast, or that lies outside the body without a bracket marked as an assumption; [] when there are none.
    require_browser(p: dict) -> dict
        p itself, or ValueError for a profile that is not a browser profile (the carry-over checks run on browser
        profiles only).
    value(path: str)
        the value at a dotted key of ASSUMPTIONS' form ('robot.device.odometry.kappa_m', 'sensors.d455.width');
        KeyError for a path that names no leaf.
Each profile's 'gravity' is the g of its motion and IMU: lidar.js's 9.81 in the browser profiles, standard gravity
9.80665 in the device profiles.

The module imports only the standard library and reads and writes no file.
"""
from __future__ import annotations

import copy
import math
from typing import NamedTuple

VEHICLES = ("robot", "drone")
KINDS = ("browser", "device")
G = 9.80665                                   # standard gravity (m/s^2), for the data sheets' g
_DEG = math.pi / 180.0
_B = 0.37559 * 1.5                            # Clearpath's effective track of the Jackal (separation times multiplier)


class _V(NamedTuple):
    """A profile value with its source; assumed marks an assumption."""
    value: object
    source: str
    assumed: bool = False


def _a(value, source: str) -> _V:
    """A value marked as an assumption."""
    return _V(value, source, True)


# sources that several values share
_ROBOT_PY = "robot.py's constants (map tours-datagen 2)"
_GROUND = "vehicles.js GROUND (map collision-motion 5)"
_DRONE = "vehicles.js DRONE (map collision-motion 5)"
_PRESETS = "lidar.js LIDAR_PRESETS (map sensors-browser 4)"
_IMU_BROWSER = "lidar.js IMU_NOISE and the page's 100 ms sampling, app.js imuTick (map sensors-browser 4 and 13)"
_CLEARPATH = "clearpath_common, ROS 2 Jazzy controller settings for the Jackal (M4 design section 11)"
_JACKAL_PAGE = "Clearpath product page; Generation Robots (M4 design section 11)"
_WORKING = "the browser's working limits, kept within Clearpath's limits as the M4 design's stated choice (8.3)"
_GX5 = "MicroStrain 3DM-GX5-25 data sheet (M4 design section 11)"
_BMI = "Bosch Sensortec product page (M4 design section 11)"
_BRACKET = "the browser preset's mount on a bracket (M4 design 8.6; the plan's call 2), an assumption"
_ODO_DERIVED = ("derived from the browser's yaw-rate bias (0.004 rad/s) and yaw-rate noise (0.01 rad/s) at its "
                "working speed of 0.5 m/s and the browser profile's step of 0.05 s, with b = 0.37559 * 1.5 m "
                "(M4 design 8.7; the plan's call 2), an assumption")
_ASSIST = "Elios 3 Assist mode, Flyability instructions v1.0 and technical specifications v1 (M4 design section 11)"
_NO_FLYABILITY = "the browser's value, since Flyability publishes none (M4 design 8.4), an assumption"

_TREES = {
    ("robot", "browser"): {
        "vehicle": _V("robot", "the profile's name"),
        "kind": _V("browser", "the profile's name"),
        "gravity": _V(9.81, "lidar.js GRAVITY, the browser's IMU (map sensors-browser 4)"),
        "radius": _V(0.30, f"{_ROBOT_PY} RADIUS; {_GROUND} radius"),
        "camera_height": _V(1.43, f"{_GROUND} cameraHeight"),
        "camera_pitch": _V("level", "the plan's call 2: the robot's camera stays level along a tour"),
        "v_max": _V(0.5, f"{_ROBOT_PY} V_MAX; {_GROUND} vMax"),
        "w_max": _V(1.0, f"{_ROBOT_PY} W_MAX; {_GROUND} wMax"),
        "a_max": _V(0.5, f"{_ROBOT_PY} A_MAX; {_GROUND} aMax"),
        "alpha_max": _V(2.0, f"{_ROBOT_PY} ALPHA_MAX; {_GROUND} alphaMax"),
        "dt": _V(0.05, f"{_ROBOT_PY} DT"),
        "lookahead": _V(0.6, f"{_ROBOT_PY} LOOKAHEAD"),
        "pitch_deg": _V((-40.0, 40.0), f"{_GROUND} pitchMin and pitchMax"),
        "pitch_rate_deg": _V(45.0, f"{_GROUND} pitchRate"),
        "step": _V("hold", "robot.py step_unicycle holds each command over its step (M4 design 8.3)"),
        "wheel": _V(None, "the browser's ground vehicle has no wheel geometry (vehicles.js GroundVehicle)"),
        "imu": {"model": _V("browser", "lidar.js imuFrom (map sensors-browser 11)"),
                "rate_hz": _V(10.0, _IMU_BROWSER),
                "accel_sigma": _V(0.02, _IMU_BROWSER),
                "gyro_sigma": _V(0.002, _IMU_BROWSER)},
        "odometry": {"model": _V("browser", "sensors.js Odometry (map sensors-browser 14 and 15)")},
        "lidars": _V(("ugv_3d", "ugv_2d"), f"{_PRESETS}, the ground vehicle's presets"),
        "depth_camera": _V(None, "the browser carries no depth camera device (its depth view is the true geometry)"),
        "lidar_rigs": {"ugv_3d": {"rate_hz": _V(10.0, f"{_PRESETS} ugv_3d rateHz"),
                                  "mount": _V((0.1, 0.0, 0.75), f"{_PRESETS} ugv_3d mount")},
                       "ugv_2d": {"rate_hz": _V(15.0, f"{_PRESETS} ugv_2d rateHz"),
                                  "mount": _V((0.3, 0.0, 0.25), f"{_PRESETS} ugv_2d mount")}},
    },
    ("robot", "device"): {
        "vehicle": _V("robot", "the profile's name"),
        "kind": _V("device", "the profile's name"),
        "gravity": _V(G, "standard gravity (the data sheets' g)"),
        "body": {"length": _V(0.508, _JACKAL_PAGE), "width": _V(0.430, _JACKAL_PAGE),
                 "height": _V(0.250, _JACKAL_PAGE), "mass_kg": _V(17.0, _JACKAL_PAGE),
                 "payload_kg": _V(20.0, _JACKAL_PAGE),
                 "payload_rough_kg": _V(10.0, f"{_JACKAL_PAGE}, on rough ground")},
        "radius": _a(0.5 * math.hypot(0.508, 0.430), "derived: half the diagonal of the Jackal's footprint, with "
                                                       "the footprint centred on the turning axis (M4 design 8.2)"),
        "camera_height": _a(1.43, "the browser's camera height on a mast at the reference point (M4 design 8.3)"),
        "camera_pitch": _a("level", "the plan's call 2: the robot's camera stays level along a tour"),
        "v_max": _V(0.5, _WORKING),
        "w_max": _V(1.0, _WORKING),
        "a_max": _V(0.5, _WORKING),
        "alpha_max": _V(2.0, _WORKING),
        "dt": _V(0.05, f"{_ROBOT_PY} DT: the tracker sets commands every 0.05 s in both profiles (M4 design 8.3)"),
        "lookahead": _V(0.6, f"{_ROBOT_PY} LOOKAHEAD: the tracker of both profiles (M4 design 8.3)"),
        "pitch_deg": _V((-40.0, 40.0), "the browser's camera mount, kept on the Jackal (M4 design 8.5)"),
        "pitch_rate_deg": _V(45.0, "the browser's camera mount, kept on the Jackal (M4 design 8.5)"),
        "controller": {"v": _V(2.0, _CLEARPATH), "w": _V(4.0, _CLEARPATH), "a": _V(2.0, _CLEARPATH),
                       "alpha": _V(4.0, _CLEARPATH)},
        "wheel": {"separation": _V(0.37559, _CLEARPATH), "multiplier": _V(1.5, _CLEARPATH),
                  "radius": _V(0.098, _CLEARPATH)},
        "step": _V("ramp", "the device profile ramps v and omega within each step (M4 design 8.3)"),
        "imu": {"model": _V("device", "Kalibr's IMU noise model (M4 design 8.7)"),
                "device": _a("3DM-GX5-25", "a documented stand-in, since the Jackal names no IMU (M4 design 8.7)"),
                "rate_hz": _V(200.0, "the plan's call 2 (sample rates)"),
                "accel_nd": _V(25e-6 * G, f"{_GX5}: 25 ug/sqrt(Hz)"),
                "gyro_nd": _V(0.005 * _DEG, f"{_GX5}: 0.005 deg/s/sqrt(Hz)"),
                "accel_bi": _V(0.04e-3 * G, f"{_GX5}: bias instability 0.04 mg"),
                "gyro_bi": _V(8.0 * _DEG / 3600.0, f"{_GX5}: bias instability 8 deg/h")},
        "odometry": {
            "model": _V("device", "the standard two-part model of wheel odometry, the user's choice of 10 Dec 2026 "
                                  "(M4 design 8.7)"),
            "platform_seed": _a(20261211, "the one Jackal of M4, whose wheel errors are drawn once (the user's "
                                          "approval of 11 Dec 2026; the plan's call 2)"),
            "scale_sigma": _a(0.01, "the browser's scale error (sensors.js Odometry), kept for the Jackal (M4 design "
                                    "8.7)"),
            "diameter_sigma": _a(0.004 * _B / 0.5, _ODO_DERIVED),
            "kappa_m": _a(0.01 ** 2 * 0.05 * _B ** 2 / (2 * 0.5), _ODO_DERIVED),
            "track_mean": _a(1.0, "the centre of the track factor, Clearpath's effective track; no measured value "
                                  "for a Jackal was found (M4 design 8.7)"),
            "track_robot_sigma": _a(0.05, "the stated spread of the robot's part of the track factor, drawn once "
                                          "from the platform seed (the user's split of 11 Dec 2026; M4 design 8.7)"),
            "track_tour_sigma": _a(0.02, "the stated spread of each tour's part of the track factor, near the upper "
                                         "end of the changes that tyre pressure and floor gave in Mandow et al. "
                                         "2007 (the user's split of 11 Dec 2026; M4 design 8.7)"),
            "track_clip": _a((0.85, 1.15), "the clip of each tour's track factor (the plan's call 2)")},
        "lidars": _V(("vlp16", "lms111"), "the Jackal's 3D option and its 2D scanner (M4 design 8.6)"),
        "depth_camera": _V("d455", "the RealSense D455 on the robot (M4 design 8.5)"),
        "battery_wh": _V(270.0, f"{_JACKAL_PAGE} (M4 design 8.11)"),
        "power_limit_w": _a(60.0, "at least 4.5 h of sensing on the 270 Wh battery (the plan's Task 2)"),
        "mounts": {"imu": _a((0.0, 0.0, 0.15), "inside the body above the reference point (the plan's Task 2)"),
                   "d455": _a((0.20, 0.0, 0.43), "on a post of about 0.12 m on the front of the lid, as "
                              "Clearpath's own posts and pivot mounts hold sensors, raised from the plan's 0.30 m so "
                              "that its whole field of view clears the LMS111's housing (the final review of M4)"),
                   "d455_facing": _a("forward", "the D455 looks along the body's x axis (the plan's Task 2)"),
                   "mast": _a((0.0, 0.0), "the camera mast at the reference point (M4 design 8.5)"),
                   "mast_diameter": _a(0.04, "the camera mast's diameter (the plan's Task 2)")},
        "brackets": _a(("vlp16", "lms111", "d455"), "the housings that sit on brackets outside the body (M4 design "
                                                    "8.6; the plan's Task 2)"),
        "lidar_rigs": {"vlp16": {"rate_hz": _V(10.0, "Velodyne VLP-16 data sheet Rev H: 10 Hz (M4 design section 11)"),
                                 "mount": _a((0.1, 0.0, 0.75), _BRACKET)},
                       "lms111": {"rate_hz": _V(25.0, "SICK LMS111-10100 data sheet: 25 Hz (M4 design section 11)"),
                                  "mount": _a((0.3, 0.0, 0.25), _BRACKET)}},
    },
    ("drone", "browser"): {
        "vehicle": _V("drone", "the profile's name"),
        "kind": _V("browser", "the profile's name"),
        "gravity": _V(9.81, "lidar.js GRAVITY, the browser's IMU (map sensors-browser 4)"),
        "radius": _V(0.35, f"{_DRONE} radius"),
        "v_h": _V(2.0, f"{_DRONE} vHorizontal"),
        "v_v": _V(1.0, f"{_DRONE} vVertical"),
        "a_h": _V(2.0, f"{_DRONE} aHorizontal"),
        "a_v": _V(1.5, f"{_DRONE} aVertical"),
        "yaw_rate_deg": _V(90.0, f"{_DRONE} yawRate"),
        "gimbal_deg": _V((-90.0, 30.0), f"{_DRONE} gimbalMin and gimbalMax"),
        "gimbal_rate_deg": _V(60.0, f"{_DRONE} gimbalRate"),
        "attitude": _V("level", "the browser's body stays level; its drawn tilt is only drawn (M4 design 8.4)"),
        "flight_time_s": _V(None, "the browser has no battery, so a tour is one flight"),
        "imu": {"model": _V("browser", "lidar.js imuFrom (map sensors-browser 11)"),
                "rate_hz": _V(10.0, _IMU_BROWSER),
                "accel_sigma": _V(0.02, _IMU_BROWSER),
                "gyro_sigma": _V(0.002, _IMU_BROWSER)},
        "lidars": _V(("drone_3d",), f"{_PRESETS}, the drone's preset"),
        "depth_camera": _V(None, "the browser carries no depth camera device"),
        "lidar_rigs": {"drone_3d": {"rate_hz": _V(10.0, f"{_PRESETS} drone_3d rateHz"),
                                    "mount": _V((0.0, 0.0, -0.12), f"{_PRESETS} drone_3d mount")}},
    },
    ("drone", "device"): {
        "vehicle": _V("drone", "the profile's name"),
        "kind": _V("device", "the profile's name"),
        "gravity": _V(G, "standard gravity (the data sheets' g)"),
        "cage": {"diameter": _V(0.480, "Rise Geo and Nexxis product pages (M4 design section 11)"),
                 "height": _V(0.380, "Rise Geo and Nexxis product pages (M4 design section 11)")},
        "radius": _V(0.24, "half the Elios 3's cage diameter (M4 design 8.2)"),
        "mass_kg": _V(2.412, "with the standard LiDAR: Flyability knowledge base; MFE data sheet (M4 design section "
                             "11)"),
        "mtow_kg": _V(2.5, "Flyability's 2022 specification (M4 design 8.4)"),
        "v_h": _V(1.5, _ASSIST),
        "v_v": _V(1.0, "the browser's vertical limit, within Assist mode's 1.3 m/s (M4 design 8.4)"),
        "a_h": _a(2.0, _NO_FLYABILITY),
        "a_v": _a(1.5, _NO_FLYABILITY),
        "yaw_rate_deg": _a(90.0, _NO_FLYABILITY),
        "tilt_max_deg": _a(15.0, "the largest tilt allowed in planning (the plan's Task 2)"),
        "thrust_per_weight_max": _V(math.hypot(2.0, G + 1.5) / G, "derived: hypot(a_h, g + a_v) / g"),
        "flight_time_s": _V(550.0, "9 min 10 s with the Rev 6 LiDAR and the standard battery (Flyability news, M4 "
                                   "design section 11)"),
        "attitude": _V("flat", "attitude by differential flatness (Mellinger and Kumar 2011; M4 design 8.4)"),
        "gimbal_deg": _V((-90.0, 30.0), "the browser's gimbal, kept (M4 design 8.4)"),
        "gimbal_rate_deg": _V(60.0, "the browser's gimbal, kept (M4 design 8.4)"),
        "imu": {"model": _V("device", "Kalibr's IMU noise model (M4 design 8.7)"),
                "device": _a("BMI088", "a documented stand-in, since the Elios 3 names no IMU (M4 design 8.7)"),
                "rate_hz": _V(200.0, "the plan's call 2 (sample rates)"),
                "accel_nd": _V(175e-6 * G, f"{_BMI}: 175 ug/sqrt(Hz)"),
                "gyro_nd": _V(0.014 * _DEG, f"{_BMI}: 0.014 deg/s/sqrt(Hz)"),
                "accel_bi": _a(30e-6 * G, "Bosch's flyer and forum, medium confidence (the plan's call 2): 30 ug"),
                "gyro_bi": _a(2.0 * _DEG / 3600.0, "Bosch's flyer and forum, medium confidence (the plan's call 2): "
                                                   "2 deg/h")},
        "mounts": {"imu": _a((0.0, 0.0, 0.0), "the flight controller at the body's centre (the plan's Task 2)")},
        "brackets": _a((), "the Elios 3's housings sit inside its cage (the plan's Task 2)"),
        "lidars": _V(("os0_32",), "the Elios 3's standard LiDAR, an Ouster OS0-32 Rev 6.2 (M4 design 8.6)"),
        "depth_camera": _V(None, "the user's decision of 10 Dec 2026: the drone carries no depth camera"),
        "lidar_rigs": {"os0_32": {"rate_hz": _a(10.0, "Ouster's default mode of 1024 columns at 10 Hz, assumed (M4 "
                                                      "design 8.6)"),
                                  "mount": _a((-0.10, 0.0, 0.12), "upright at the rear of the aircraft, where "
                                                                  "Flyability places it (M4 design 8.6)")}},
    },
}

_HOUSING = ("approximate size as the maker's data sheet gives it, not checked against the sheet when the plan was "
            "made (11 Dec 2026), an assumption")
_SENSOR_TREE = {
    "camera": {"width": _V(1920, "croprule's fixed camera (camera.INTRINSICS)"),
               "height": _V(1080, "croprule's fixed camera (camera.INTRINSICS)"),
               "fx": _V(976.9, "croprule's fixed camera (camera.INTRINSICS)"),
               "fy": _V(976.9, "croprule's fixed camera (camera.INTRINSICS)"),
               "cx": _V(960.0, "croprule's fixed camera (camera.INTRINSICS)"),
               "cy": _V(540.0, "croprule's fixed camera (camera.INTRINSICS)")},
    "d455": {"width": _V(1280, "RealSense product page (M4 design section 11)"),
             "height": _V(720, "RealSense product page (M4 design section 11)"),
             "hfov_deg": _V(87.0, "RealSense product page: depth field of view (M4 design section 11)"),
             "vfov_deg": _V(58.0, "RealSense product page: depth field of view (M4 design section 11)"),
             "min_m": _V(0.52, "RealSense product page: minimum distance about 0.52 m (M4 design section 11)"),
             "max_m": _V(6.0, "RealSense product page: ideal range up to 6 m (M4 design section 11)"),
             "rms_at_4m": _V(0.02, "RealSense depth accuracy note: at most 2 % RMS at 4 m (M4 design section 11)"),
             "baseline_m": _V(0.095, "RealSense product page: 95 mm baseline (M4 design section 11)")},
    "exposure": {"key": _V(0.18, "Reinhard et al. 2002: the key value of the log-average luminance"),
                 "delta": _a(1e-6, "the small value in the log-average of Reinhard et al. 2002 (the plan's Task 2)"),
                 "stops_below": _a(2.0, "the camera's range below a sunlit mid-grey exposure (the plan's call 2)"),
                 "stops_above": _a(12.737, "sunny 16 at ISO 100 against f/2.0, 1/30 s and ISO 3200 (the plan's "
                                           "call 2)"),
                 "tau_s": _a(0.5, "the time constant of auto exposure (the plan's call 2)"),
                 "f_number": _a(2.0, "the aperture of the generic camera (the plan's call 2)"),
                 "t_max_s": _a(1 / 30, "the longest exposure time (the plan's call 2)"),
                 "iso_base": _a(100.0, "the camera's base sensitivity (the plan's call 2)"),
                 "iso_max": _a(3200.0, "the camera's largest sensitivity (the plan's call 2)")},
    "housings": {"vlp16": {"shape": _a("cylinder", _HOUSING), "diameter": _a(0.1033, _HOUSING),
                           "height": _a(0.0717, _HOUSING)},
                 "lms111": {"shape": _a("box", _HOUSING), "size": _a((0.102, 0.105, 0.162), _HOUSING)},
                 "d455": {"shape": _a("box", _HOUSING), "size": _a((0.026, 0.124, 0.029), _HOUSING)},
                 "os0_32": {"shape": _a("cylinder", _HOUSING), "diameter": _a(0.087, _HOUSING),
                            "height": _a(0.0584, _HOUSING)},
                 "3dm_gx5_25": {"shape": _a("box", _HOUSING), "size": _a((0.0366, 0.036, 0.0111), _HOUSING)},
                 "bmi088": {"shape": _a("box", "the flight controller board that carries the BMI088, an assumption"),
                            "size": _a((0.03, 0.03, 0.01), "the flight controller board that carries the BMI088, "
                                                           "an assumption")}},
}

_PAYLOAD_ROWS = (
    ("robot", "Velodyne VLP-16", 0.83, 8.0, "Velodyne data sheet, Clearpath accessory page", False),
    ("robot", "SICK LMS111-10100", 1.1, 8.0, "SICK data sheet (8 W; 35 W with its heating)", False),
    ("robot", "Intel RealSense D455", 0.1, 3.5, "not published; user figures (M4 design 8.11)", True),
    ("robot", "MicroStrain 3DM-GX5-25", 0.1, 1.0, "at most 0.1 kg and under 1 W (M4 design 8.11)", True),
    ("robot", "camera mast of 1.43 m", 2.0, 0.0, "at most 2 kg (M4 design 8.11; the plan's Task 2)", True),
    ("robot", "robot camera", 0.3, 3.0, "a generic camera within its payload row (the plan's call 3)", True),
    ("robot", "computer for SLAM", 1.0, 25.0, "about 1 kg and 25 W at most (M4 design 8.11)", True),
    ("drone", "Elios 3 with its camera, thermal camera, lights, OS0-32, Xavier NX computer and IMUs", 2.412, None,
     "Flyability: the kit is part of the aircraft's 2412 g (M4 design 8.11)", False),
)
PAYLOAD = tuple({"vehicle": v, "item": item, "mass_kg": m, "power_w": w, "source": s, "assumption": a}
                for v, item, m, w, s, a in _PAYLOAD_ROWS)


def _split(tree: dict, prefix: str = "") -> tuple[dict, dict, set]:
    """The values, the sources by dotted leaf key and the dotted keys of the assumptions of a tree of _V leaves."""
    values, srcs, assumed = {}, {}, set()
    for key, item in tree.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            v, s, a = _split(item, dotted)
            values[key] = v
            srcs.update(s)
            assumed |= a
        else:
            values[key] = item.value
            srcs[dotted] = item.source
            if item.assumed:
                assumed.add(dotted)
    return values, srcs, assumed


_VALUES, _SOURCES, _assumed = {}, {}, set()
for (_vehicle, _kind), _tree in _TREES.items():
    _v, _s, _a_keys = _split(_tree)
    _VALUES[(_vehicle, _kind)] = _v
    _SOURCES[(_vehicle, _kind)] = _s
    _assumed |= {f"{_vehicle}.{_kind}.{k}" for k in _a_keys}
SENSORS, SENSOR_SOURCES, _sensor_assumed = _split(_SENSOR_TREE, "sensors")
SENSOR_SOURCES = dict(SENSOR_SOURCES)
ASSUMPTIONS = frozenset(_assumed | _sensor_assumed)
_IMU_HOUSING = {"3DM-GX5-25": "3dm_gx5_25", "BMI088": "bmi088"}


def _pair(vehicle: str, kind: str) -> tuple[str, str]:
    if vehicle not in VEHICLES or kind not in KINDS:
        raise ValueError(f"no profile for {vehicle!r} and {kind!r}; vehicles {VEHICLES}, kinds {KINDS}")
    return vehicle, kind


def profile(vehicle: str, kind: str) -> dict:
    """A deep copy of the profile of vehicle ('robot' or 'drone') and kind ('browser' or 'device'); ValueError for
    another pair."""
    return copy.deepcopy(_VALUES[_pair(vehicle, kind)])


def sources(vehicle: str, kind: str) -> dict[str, str]:
    """Every dotted leaf key of the profile mapped to its source text; ValueError for an unknown pair."""
    return dict(_SOURCES[_pair(vehicle, kind)])


def require_browser(p: dict) -> dict:
    """p, when it is a browser profile; ValueError otherwise (a carry-over check never runs with the device
    profile)."""
    if not isinstance(p, dict) or p.get("kind") != "browser":
        kind = p.get("kind") if isinstance(p, dict) else p
        raise ValueError(f"a carry-over check needs a browser profile, not {kind!r}")
    return p


def payload_check(vehicle: str) -> dict:
    """The payload of the device profile's vehicle against its limits: for the robot the PAYLOAD rows' mass and power
    against the rough-ground payload and the power limit, for the drone the aircraft's mass with its kit against its
    maximum take-off mass (its power lies in the aircraft). ValueError for an unknown vehicle."""
    p = profile(vehicle, "device")
    rows = [row for row in PAYLOAD if row["vehicle"] == vehicle]
    if vehicle == "robot":
        mass = sum(row["mass_kg"] for row in rows)
        power = sum(row["power_w"] for row in rows)
        limit, power_limit = p["body"]["payload_rough_kg"], p["power_limit_w"]
        return {"mass_kg": mass, "power_w": power, "limit_kg": limit, "power_limit_w": power_limit,
                "within": mass <= limit and power <= power_limit}
    mass, limit = p["mass_kg"], p["mtow_kg"]
    return {"mass_kg": mass, "power_w": None, "limit_kg": limit, "power_limit_w": None, "within": mass <= limit}


def _half_extents(housing: dict, facing_forward: bool = True) -> tuple[float, float, float]:
    """The half sizes along x, y and z of a housing's axis-aligned box (a cylinder stands upright)."""
    if housing["shape"] == "cylinder":
        return housing["diameter"] / 2, housing["diameter"] / 2, housing["height"] / 2
    sx, sy, sz = housing["size"]
    return (sx / 2, sy / 2, sz / 2) if facing_forward else (sy / 2, sx / 2, sz / 2)


def _box(centre, half) -> tuple:
    return tuple((c - h, c + h) for c, h in zip(centre, half))


def _overlap(a, b) -> bool:
    """Two boxes share a volume (touching is not overlapping)."""
    return all(lo1 < hi2 and lo2 < hi1 for (lo1, hi1), (lo2, hi2) in zip(a, b))


def _inside_body(box, p: dict, vehicle: str) -> bool:
    if vehicle == "robot":
        b = p["body"]
        body = ((-b["length"] / 2, b["length"] / 2), (-b["width"] / 2, b["width"] / 2), (0.0, b["height"]))
        return all(lo >= blo and hi <= bhi for (lo, hi), (blo, bhi) in zip(box, body))
    r, h = p["cage"]["diameter"] / 2, p["cage"]["height"] / 2
    corners = [(x, y) for x in box[0] for y in box[1]]
    return all(math.hypot(x, y) <= r for x, y in corners) and box[2][0] >= -h and box[2][1] <= h


def mount_check(vehicle: str, prof: dict | None = None) -> list[str]:
    """The problems of the device profile's housings (or of prof, a device profile of vehicle): each housing is a box
    of SENSORS['housings'] centred at its mount (an upright cylinder as its bounding box). A housing that overlaps
    another housing or the robot's mast, or that lies outside the body (the robot's box of length, width and height
    above the floor, the drone's cage) without being one of the profile's brackets, is a problem; [] when there are
    none. ValueError for an unknown vehicle."""
    p = prof if prof is not None else profile(vehicle, "device")
    if vehicle not in VEHICLES:
        raise ValueError(f"no vehicle {vehicle!r}; vehicles {VEHICLES}")
    housings = SENSORS["housings"]
    boxes = {"imu": _box(p["mounts"]["imu"], _half_extents(housings[_IMU_HOUSING[p["imu"]["device"]]]))}
    if p.get("depth_camera") == "d455":
        boxes["d455"] = _box(p["mounts"]["d455"], _half_extents(housings["d455"], p["mounts"]["d455_facing"] ==
                                                                "forward"))
    for name, rig in p["lidar_rigs"].items():
        boxes[name] = _box(rig["mount"], _half_extents(housings[name]))
    problems = []
    names = sorted(boxes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if _overlap(boxes[a], boxes[b]):
                problems.append(f"{a} overlaps {b}")
    if vehicle == "robot":
        mx, my = p["mounts"]["mast"]
        r = p["mounts"]["mast_diameter"] / 2
        mast = ((mx - r, mx + r), (my - r, my + r), (p["body"]["height"], p["camera_height"]))
        problems += [f"{a} overlaps the mast" for a in names if _overlap(boxes[a], mast)]
    problems += [f"{a} lies outside the body on no bracket" for a in names
                 if a not in p["brackets"] and not _inside_body(boxes[a], p, vehicle)]
    return problems


def value(path: str):
    """The value at a dotted key of ASSUMPTIONS' form; KeyError for a path that names no leaf."""
    names = path.split(".")
    if names[0] == "sensors":
        node, keys = SENSORS, names[1:]
    elif len(names) >= 3 and (names[0], names[1]) in _VALUES:
        node, keys = _VALUES[(names[0], names[1])], names[2:]
    else:
        raise KeyError(path)
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            raise KeyError(path)
        node = node[k]
    if isinstance(node, dict):
        raise KeyError(path)
    return copy.deepcopy(node)
