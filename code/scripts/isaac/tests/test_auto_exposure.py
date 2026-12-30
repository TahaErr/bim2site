"""M4 Task 14: auto exposure (auto_exposure.py): the reflected-light meter on relative luminance with the key 0.18,
its range in stops around the sunlit exposure, the smoothing over a tour, the split into time and gain, and the image
through encode.post_rgb."""
import math

import numpy as np

import auto_exposure as AE
import encode
import labels
import look
import profiles
from conftest import loaded_on_import

EXP = profiles.SENSORS["exposure"]
POSE = {"x": 1.0, "y": 2.0, "z": 1.43, "h": 1.43, "yaw_deg": 30.0, "pitch_deg": 5.0, "roll_deg": 0.0}


def test_uniform_scene_maps_to_key():
    mask = np.ones((20, 30), bool)
    for y in (0.18, 0.02, 0.9, 3.0):
        lum = np.full((20, 30), y)
        avg = AE.log_average(lum, mask)
        scale = 0.18 / avg
        after = AE.log_average(lum * scale, mask)
        assert abs(after - (0.18 + 1e-6 * (1 - 0.18 / (y + 1e-6)))) <= 1e-12, y
    rgb = np.ones((2, 2, 3)) * np.array([0.5, 0.25, 1.0])
    assert np.all(AE.luminance(rgb) == 0.2126 * 0.5 + 0.7152 * 0.25 + 0.0722 * 1.0)


def test_sky_left_out():
    lum = np.full((10, 10), 0.3)
    lum[:3] = 500.0
    mask = np.ones((10, 10), bool)
    mask[:3] = False
    assert abs(AE.log_average(lum, mask) - (0.3 + 1e-6)) <= 1e-12


def test_range_clamps():
    el = 40.0
    sunlit = AE.sunlit_scale(el)
    assert abs(sunlit - math.pi / (look.sun_intensity(el) * AE.luminance(np.array(look.sun_colour(el))))) <= 1e-15
    mask = np.ones((4, 4), bool)
    key_y = 0.18 / sunlit                              # a scene that meters at the sunlit exposure
    assert abs(AE.metered_scale(np.full((4, 4), key_y), mask, el, EXP) / (0.18 / (key_y + 1e-6)) - 1) <= 1e-12
    dark = AE.metered_scale(np.full((4, 4), key_y / 2 ** 14), mask, el, EXP)
    bright = AE.metered_scale(np.full((4, 4), key_y * 2 ** 3), mask, el, EXP)
    assert dark == sunlit * 2 ** 12.737 and bright == sunlit * 2 ** -2


def test_smoothing_step_response():
    tau = EXP["tau_s"]
    out = AE.smooth([1.0, 2.0, 2.0], [0.0, tau, 2 * tau], tau)
    assert out[0] == 1.0
    assert abs(math.log2(out[1]) - (1 - math.exp(-1))) <= 1e-9
    assert abs(math.log2(out[2]) - (1 - math.exp(-1) + (1 - math.exp(-1)) * math.exp(-1))) <= 1e-9


def test_split():
    el = 50.0
    sunlit = AE.sunlit_scale(el)
    s = AE.split(sunlit, el, EXP)
    assert abs(s["ev100"] - math.log2(16 ** 2 * 100)) <= 1e-12 and s["f_number"] == 2.0
    assert s["iso"] == 100.0 and abs(s["t_s"] - 4 / 2 ** s["ev100"]) <= 1e-18
    dim = AE.split(sunlit * 2 ** 9, el, EXP)          # EV100 about 5.6: 1/30 s and a gain above 100
    assert dim["t_s"] == EXP["t_max_s"] and 100.0 < dim["iso"] < 3200.0
    dark = AE.split(sunlit * 2 ** 12.737, el, EXP)    # 12.737 stops lie above the exact 12.73697: the cap holds
    assert dark["t_s"] == EXP["t_max_s"] and dark["iso"] == 3200.0


def test_smooth_starts_at_the_metered_value():
    rng = np.random.default_rng(13)
    for m in rng.uniform(0.01, 40.0, 300):
        assert AE.smooth([float(m)], [0.0], 0.5) == [float(m)]
    got = AE.smooth([2.0, 8.0], [0.0, 1e9], 0.5)
    assert got[0] == 2.0 and abs(got[1] - 8.0) <= 1e-12


def test_expose_matches_encode():
    rng = np.random.default_rng(2)
    hdr = np.concatenate([rng.uniform(0, 2, (36, 64, 3)), np.ones((36, 64, 1))], axis=2).astype(np.float32)
    sem = np.full((36, 64), 3, np.int32)
    sem[:6] = labels.SKY
    depth = rng.uniform(1, 30, (36, 64))
    record = {"pose": POSE, "exposure": 0.9, "sun": {"sun_elevation": 35.0, "sun_azimuth": 120.0}}
    got = AE.expose(hdr, sem, depth, record["exposure"], record)
    want = encode.post_rgb(hdr, sem, depth, POSE, 35.0, 120.0, 0.9)
    assert got.dtype == np.uint8 and np.array_equal(got, want)


def test_auto_exposure_repeats():
    rng = np.random.default_rng(3)
    lum = rng.uniform(0.01, 2, (40, 40))
    mask = rng.random((40, 40)) > 0.2
    a = AE.metered_scale(lum, mask, 30.0, EXP)
    assert a == AE.metered_scale(lum.copy(), mask.copy(), 30.0, EXP)
    assert AE.smooth([a, 2 * a], [0.0, 0.1], 0.5) == AE.smooth([a, 2 * a], [0.0, 0.1], 0.5)


def test_auto_exposure_imports_light():
    assert loaded_on_import("auto_exposure", ["pxr", "omni", "isaacsim", "collision", "trajectory", "frozen",
                                              "states", "clutter"]) == []
