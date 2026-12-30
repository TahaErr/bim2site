"""M4 Task 10: the LiDAR parameter files, the beam tables, the RTX attributes with Isaac's noise off, the seeded noise
and drop-out of this project, and the placement of each return at its own time (lidar_model.py)."""
import json
import math
import os

import numpy as np
import pytest

import lidar_model as LM
import profiles
from conftest import ISAAC_DIR, needs_node, run_node

BROWSER = {"ugv_3d": ("robot", "browser"), "ugv_2d": ("robot", "browser"), "drone_3d": ("drone", "browser")}
DEVICE = {"vlp16": ("robot", "device"), "lms111": ("robot", "device"), "os0_32": ("drone", "device")}


@needs_node
def test_browser_presets_match_lidar_js(tmp_path):
    resp = run_node("sensors_ref.mjs", {"fn": "presets"}, tmp_path)["results"]
    angles = run_node("sensors_ref.mjs", {"fn": "beamAngles", "presets": list(BROWSER)}, tmp_path)["results"]
    for name, ang in zip(BROWSER, angles):
        prof, pre = LM.load(name), resp[name]
        assert (prof["rate_hz"], prof["h_fov_deg"], prof["h_res_deg"]) == (pre["rateHz"], pre["hFovDeg"],
                                                                          pre["hResDeg"])
        assert (prof["range_min_m"], prof["range_max_m"]) == (pre["rangeMin"], pre["rangeMax"])
        assert prof["sigma"] == [[None, pre["noiseSigma"]]] and prof["dropout_cos"] == pre["dropoutCos"]
        m = pre["mount"]
        assert prof["mount"] == {"x": m["x"], "y": m["y"], "z": m["z"], "yaw_deg": m["yawDeg"],
                                 "pitch_deg": m["pitchDeg"], "roll_deg": m["rollDeg"]}
        assert prof["vehicle"] == {"ground": "robot", "drone": "drone"}[pre["vehicle"]]
        assert prof["device"] == pre["name"]
        table = LM.beam_table(prof)
        assert table["elevations_deg"] == ang["elevationDeg"] and table["azimuths_deg"] == ang["azimuthDeg"]
        assert len(table["elevations_deg"]) == ang["channels"] and len(table["azimuths_deg"]) == ang["columns"]


def test_device_files_match_datasheets():
    v = LM.load("vlp16")
    assert v["elevations_deg"] == [-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15]
    assert (v["rate_hz"], v["h_fov_deg"], v["h_res_deg"], v["range_min_m"], v["range_max_m"]) == (10, 360, 0.2, 0.9,
                                                                                                   100)
    assert v["sigma"] == [[None, 0.03]]
    s = LM.load("lms111")
    assert s["elevations_deg"] == [0] and (s["rate_hz"], s["h_fov_deg"], s["h_res_deg"]) == (25, 270, 0.25)
    assert (s["range_min_m"], s["range_max_m"], s["sigma"]) == (0.5, 20, [[None, 0.012]])
    o = LM.load("os0_32")
    assert o["elevations_deg"] == [45 - 90 * k / 31 for k in range(32)]
    assert (o["rate_hz"], o["h_res_deg"], o["range_min_m"], o["range_max_m"]) == (10, 360 / 1024, 0.3, 50)
    assert o["sigma"] == [[1, 0.02], [10, 0.01], [15, 0.015], [None, 0.05]]
    assert len(LM.beam_table(o)["azimuths_deg"]) == 1024 and len(LM.beam_table(v)["azimuths_deg"]) == 1800
    assert len(LM.beam_table(s)["azimuths_deg"]) == 1081
    for name, (vehicle, kind) in {**DEVICE, **BROWSER}.items():
        prof = LM.load(name)
        rig = profiles.profile(vehicle, kind)["lidar_rigs"][name]
        assert prof["rate_hz"] == rig["rate_hz"] and prof["vehicle"] == vehicle
        m = prof["mount"]
        assert (m["x"], m["y"], m["z"]) == tuple(rig["mount"]) and (m["yaw_deg"], m["pitch_deg"], m["roll_deg"]) == (
            0, 0, 0)
    for name in DEVICE:
        prof = LM.load(name)
        assert prof["dropout_cos"] == 0.08 and {"mount", "dropout_cos"} <= set(prof["assumptions"])
    assert {"range_min_m", "sigma"} <= set(LM.load("vlp16")["assumptions"])
    assert {"rate_hz", "h_res_deg"} <= set(LM.load("os0_32")["assumptions"])


def test_omni_attributes_near_range():
    """RTX's echo separation, whose schema default of 0.4 m left no return nearer than 0.4 m in the tour runs of
    11 Dec 2026 (the browser's 2D and 3D LiDARs' nearest hits 0.40001 and 0.40002 m against their near ranges of 0.1
    and 0.3 m), is set to each LiDAR's own near range (11 Dec 2026)."""
    core = "omni:sensor:Core:"
    for name in (*DEVICE, *BROWSER):
        prof = LM.load(name)
        att = LM.omni_attributes(prof)
        assert att[core + "minDistBetweenEchosM"] == prof["range_min_m"] == att[core + "nearRangeM"], name


def test_omni_attributes_noise_off():
    core = "omni:sensor:Core:"
    for name in (*DEVICE, *BROWSER):
        prof = LM.load(name)
        att = LM.omni_attributes(prof)
        for key in ("rangeAccuracyM", "azimuthErrorMean", "azimuthErrorStd", "elevationErrorMean",
                    "elevationErrorStd"):
            assert att[core + key] == 0, (name, key)
        assert att[core + "originErrorMean"] == [0.0, 0.0, 0.0] and att[core + "originErrorStd"] == [0.0, 0.0, 0.0]
        assert att[core + "skipDroppingInvalidPoints"] is True
        n = len(prof["elevations_deg"])
        assert att[core + "numberOfEmitters"] == att[core + "numberOfChannels"] == n
        assert len(att[core + "emitterState:s001:elevationDeg"]) == n
        assert att[core + "emitterState:s001:channelId"] == list(range(1, n + 1))
        assert att["omni:sensor:tickRate"] == att[core + "scanRateBaseHz"] == prof["rate_hz"]
        assert (att[core + "nearRangeM"], att[core + "farRangeM"]) == (prof["range_min_m"], prof["range_max_m"])
        assert all(k.startswith("omni:sensor:") for k in att) and "auxOutputType" not in json.dumps(att)
        # the rotor frame of RTX (probe runs 2 and 3, the SICK TiM781 tutorial): the Cartesian azimuth of tick k is
        # k * step - startAzimuthOffsetDeg, so an offset of 180 puts tick k on beam_table's column k. Every LiDAR is
        # authored as a full turn (probe run 8: RTX's 270 deg sector output left its 240 edge beams unfired), and a
        # sector's column is the tick minus its first tick, sector_first_tick
        assert att[core + "startAzimuthOffsetDeg"] == 180.0
        assert (att[core + "validStartAzimuthDeg"], att[core + "validEndAzimuthDeg"]) == (0.0, 360.0)
        h = float(prof["h_fov_deg"])
        step = float(prof["h_res_deg"])
        first = LM.sector_first_tick(prof)
        table = LM.beam_table(prof)["azimuths_deg"]
        if h >= 360:
            assert first == 0
        else:
            assert [(first + c) * step - 180.0 for c in range(len(table))] == table


def test_files_are_json():
    folder = os.path.join(ISAAC_DIR, "lidar_profiles")
    names = sorted(f[:-5] for f in os.listdir(folder) if f.endswith(".json"))
    assert names == sorted([*DEVICE, *BROWSER])

    def refuse(text):
        raise ValueError(text)

    for name in names:
        with open(os.path.join(folder, name + ".json"), "rb") as f:
            data = f.read()
        assert b"\r" not in data
        parsed = json.loads(data.decode("utf-8"), parse_constant=refuse)
        assert parsed["name"] == name and set(parsed) == set(LM.FIELDS)


def synthetic_returns(n, prof, seed=0):
    rng = np.random.default_rng(seed)
    ranges = rng.uniform(prof["range_min_m"] + 0.2, prof["range_max_m"] * 0.9, n)
    el = np.radians(rng.uniform(-10, 10, n))
    az = np.radians(rng.uniform(-180, 180, n))
    dirs = np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    hit = rng.random(n) < 0.9
    pts = (dirs * ranges[:, None]).astype(np.float32)
    pts[~hit] = np.nan
    return {"points": pts, "ranges": np.where(hit, ranges, np.nan), "channel": np.zeros(n, np.int32),
            "column": np.arange(n, dtype=np.int32), "time_offset_s": np.zeros(n), "cos_incidence": rng.uniform(0, 1, n),
            "element": np.where(hit, 7, -1).astype(np.int64), "cls": np.where(hit, 3, 0).astype(np.int32), "hit": hit}


def test_noise_streams_repeat():
    prof = LM.load("vlp16")
    ret = synthetic_returns(2000, prof)
    a = LM.add_noise(ret, prof, LM.noise_rng(20261210, "vlp16", 3))
    b = LM.add_noise(ret, prof, LM.noise_rng(20261210, "vlp16", 3))
    c = LM.add_noise(ret, prof, LM.noise_rng(20261210, "vlp16", 4))
    for key in LM.RETURN_ARRAYS:
        np.testing.assert_array_equal(a[key], b[key])
    assert not np.array_equal(a["ranges"], c["ranges"], equal_nan=True)
    np.testing.assert_array_equal(ret["hit"], synthetic_returns(2000, prof)["hit"])       # the input is not changed


def test_noise_statistics():
    prof = LM.load("os0_32")
    ret = synthetic_returns(100000, prof, 1)
    out = LM.add_noise(ret, prof, LM.noise_rng(1, "os0_32", 0))
    below = ret["hit"] & (np.abs(ret["cos_incidence"]) < prof["dropout_cos"])
    assert np.array_equal(out["hit"], ret["hit"] & ~below)
    assert np.all(np.isnan(out["ranges"][~out["hit"]]))
    kept = out["hit"]
    err = out["ranges"][kept] - ret["ranges"][kept]
    r = ret["ranges"][kept]
    lo = 0.0
    for up_to, sigma in prof["sigma"]:
        hi = math.inf if up_to is None else up_to
        sel = (r > lo + 0.1) & (r <= hi - 0.1) & (r < prof["range_max_m"] - 1.0)
        if sel.sum() > 500:
            assert abs(np.std(err[sel]) / sigma - 1) <= 0.05, (up_to, np.std(err[sel]), sigma)
        lo = hi
    p = out["points"][kept].astype(np.float64)
    np.testing.assert_allclose(np.linalg.norm(p, axis=1), out["ranges"][kept], rtol=1e-6)


def test_per_return_pose():
    t = np.append(np.arange(0, 20) / 200.0, 0.1)
    poses = np.column_stack([t, t * 1.0, np.zeros_like(t), np.full_like(t, 2.0), np.ones_like(t), np.zeros_like(t),
                             np.zeros_like(t), np.zeros_like(t)])
    sweep = {"t0": 0.0, "t1": 0.1, "poses": poses}
    ret = {"points": np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [np.nan] * 3], np.float32),
           "time_offset_s": np.array([0.0, 0.05, 0.02]), "hit": np.array([True, True, False])}
    out = LM.per_return_pose(ret, sweep)
    np.testing.assert_allclose(out["points_scene"][0], [1.0, 0.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(out["points_scene"][1], [1.05, 0.0, 2.0], atol=1e-12)
    assert np.all(np.isnan(out["points_scene"][2]))
    turning = poses.copy()
    ang = t * math.pi                      # a yaw rate of pi rad/s: 0.05 s turn the sensor by 9 deg
    turning[:, 4], turning[:, 7] = np.cos(ang / 2), np.sin(ang / 2)
    turning[:, 1] = 0.0
    out = LM.per_return_pose(ret, {"t0": 0.0, "t1": 0.1, "poses": turning})
    np.testing.assert_allclose(out["points_scene"][1], [math.cos(0.05 * math.pi), math.sin(0.05 * math.pi), 2.0],
                               atol=1e-12)
    with pytest.raises(ValueError):
        LM.per_return_pose({**ret, "time_offset_s": np.array([0.0, 0.2, 0.0])}, sweep)
    both = poses.copy()                    # moving and turning at once, returns between the 200 Hz rows
    both[:, 4], both[:, 7] = np.cos(ang / 2), np.sin(ang / 2)
    off = {"points": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.5, 0.1], [1.0, 1.0, 1.0]], np.float32),
           "time_offset_s": np.array([0.0012, 0.0371, 0.0503, 0.0999]), "hit": np.ones(4, bool)}
    got = LM.per_return_pose(off, {"t0": 0.0, "t1": 0.1, "poses": both})["points_scene"]
    for k, tk in enumerate(off["time_offset_s"]):
        c, s_ = math.cos(math.pi * tk), math.sin(math.pi * tk)
        px, py, pz = (float(v) for v in off["points"][k])
        np.testing.assert_allclose(got[k], [tk + c * px - s_ * py, s_ * px + c * py, 2.0 + pz], atol=1e-9)


def test_rotation_follows_each_device():
    """The VLP-16 and the OS0-32 turn clockwise seen from above (the VLP-16 manual's azimuth frame and the
    velodyne_pointcloud driver; Ouster's coordinate system page) and the LMS111 counter-clockwise (SICK's drivers);
    the browser presets keep the project's counter-clockwise turn (the final review of M4). Under CW with the offset
    180, RTX's tick k fires at the Cartesian azimuth 180 - k step, so beam_table's column c is fired by tick
    (n - c) mod n: rear, left, front, right."""
    import numpy as np
    want = {"vlp16": "cw", "os0_32": "cw", "lms111": "ccw", "ugv_3d": "ccw", "ugv_2d": "ccw", "drone_3d": "ccw"}
    for name, rot in want.items():
        prof = LM.load(name)
        assert prof["rotation"] == rot
        att = LM.omni_attributes(prof)
        assert att[LM.CORE + "rotationDirection"] == rot.upper() and att[LM.CORE + "startAzimuthOffsetDeg"] == 180.0
        table = np.asarray(LM.beam_table(prof)["azimuths_deg"])
        n = int(round(360 / float(prof["h_res_deg"])))
        cols = np.arange(len(table))
        ticks = LM.tick_of_column(prof, cols)
        assert LM.column_of_tick(prof, ticks).tolist() == cols.tolist()
        az = 180.0 - ticks * (360 / n) if rot == "cw" else ticks * (360 / n) - 180.0
        assert np.allclose((az - table + 180.0) % 360.0 - 180.0, 0.0, atol=1e-9)
    v = LM.load("vlp16")
    assert LM.tick_of_column(v, np.array([0, 450, 900, 1350])).tolist() == [0, 1350, 900, 450]
    with pytest.raises(ValueError, match="clockwise"):
        LM.omni_attributes(dict(LM.load("lms111"), rotation="cw"))
