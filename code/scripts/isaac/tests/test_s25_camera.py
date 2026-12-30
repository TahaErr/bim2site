"""M5 Task 2: the S25 camera (s25_camera.py): the Galaxy S25 profile with its sources and assumptions, the exposure
split at the profile's base ISO 50, the still meter on the pixels that are not sky, and the tour meter that smooths only
consecutive samples of a tour."""
import math
import re

import numpy as np
import pytest

import auto_exposure as AE
import profiles
import s25_camera as S
from conftest import import_closure, loaded_on_import

SUNNY = math.log2(16 ** 2 * 100)                      # sunny 16 at ISO 100, as an EV100
TAU = 0.5                                             # the S25 profile's time constant (s)


def scale_at(ev100: float, el: float) -> float:
    """The scale whose EV100 is ev100 at the sun elevation el (the split's EV100 turned round)."""
    return AE.sunlit_scale(el) * 2 ** (SUNNY - ev100)


def ev_of(f_number: float, t_s: float, iso: float) -> float:
    """The EV100 of an exposure: log2(N^2 / t) - log2(S / 100)."""
    return math.log2(f_number ** 2 / t_s) - math.log2(iso / 100)


def test_profile_values():
    assert set(S.PROFILE) == set(profiles.SENSORS["exposure"])
    assert S.PROFILE == {"key": 0.18, "delta": 1e-6, "stops_below": 2.0, "stops_above": 12.041, "tau_s": 0.5,
                         "f_number": 1.8, "t_max_s": 1 / 60, "iso_base": 50.0, "iso_max": 3200.0}
    derived = SUNNY - (math.log2(1.8 ** 2 / (1 / 60)) - math.log2(3200 / 100))
    assert S.PROFILE["stops_above"] == round(derived, 3) == 12.041


def test_sources_and_assumptions():
    assert set(S.SOURCES) == set(S.PROFILE)
    assert all(isinstance(text, str) and text.strip() for text in S.SOURCES.values())
    assert S.ASSUMPTIONS == frozenset({"iso_base", "iso_max", "stops_below", "tau_s", "key"})
    for key in ("f_number", "t_max_s", "iso_base", "iso_max", "stops_above"):   # the values from the S25 research
        assert re.search(r"\bclaims? \d+", S.SOURCES[key]), key
    for key, text in S.SOURCES.items():                                       # the mark agrees with ASSUMPTIONS
        assert text.endswith("an assumption") == (key in S.ASSUMPTIONS), key


def test_split_at_base_iso():
    got = S.split(scale_at(10.0, 45.0), 45.0)
    assert set(got) == {"t_s", "iso", "f_number", "ev100"}
    assert abs(got["ev100"] - 10.0) <= 1e-9
    assert math.isclose(got["t_s"], 3.24 * 2 / 1024, rel_tol=1e-12)
    assert got["iso"] == 50 and got["f_number"] == 1.8
    assert abs(ev_of(got["f_number"], got["t_s"], got["iso"]) - 10.0) <= 1e-9


def test_split_capped_time():
    got = S.split(scale_at(6.0, 45.0), 45.0)
    assert got["t_s"] == 1 / 60
    assert math.isclose(got["iso"], 100 * 3.24 / ((1 / 60) * 64), rel_tol=1e-12)
    assert math.isclose(got["iso"], 303.75, rel_tol=1e-12)
    assert abs(ev_of(got["f_number"], got["t_s"], got["iso"]) - 6.0) <= 1e-9
    dark = S.split(scale_at(-2.0, 45.0), 45.0)
    assert dark["t_s"] == 1 / 60 and dark["iso"] == 3200
    top = S.split(AE.sunlit_scale(45.0) * 2 ** 12.041, 45.0)  # the meter's upper clamp: 1/60 s at ISO 3200
    assert top["t_s"] == 1 / 60 and top["iso"] == 3200


def test_split_ev_matches_auto_exposure():
    rng = np.random.default_rng(25)
    for el, stops in zip(rng.uniform(5.0, 85.0, 20), rng.uniform(-2.0, 12.041, 20)):
        scale = AE.sunlit_scale(float(el)) * 2 ** float(stops)
        assert S.split(scale, float(el))["ev100"] == AE.split(scale, float(el), S.PROFILE)["ev100"]


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_split_refuses_a_scale_that_is_not_positive_and_finite(scale):
    with pytest.raises(ValueError):
        S.split(scale, 45.0)


def test_meter_still_meters_the_pixels_that_are_not_sky():
    el = 45.0
    sunlit = AE.sunlit_scale(el)
    sky = np.zeros((6, 8), bool)
    sky[:2] = True
    rgb = np.empty((6, 8, 3))
    rgb[:] = (0.1, 0.05, 0.2)
    rgb[:2] = 500.0                                   # the sky, left out of the meter
    y = 0.2126 * 0.1 + 0.7152 * 0.05 + 0.0722 * 0.2
    assert math.isclose(S.meter_still(rgb, sky, el), 0.18 / (y + 1e-6), rel_tol=1e-12)
    assert S.meter_still(np.full((6, 8, 3), 1e-9), sky, el) == sunlit * 2 ** 12.041    # the S25's range above
    assert S.meter_still(np.full((6, 8, 3), 50.0), sky, el) == sunlit * 2 ** -2.0      # and below


def test_meter_still_refuses_a_pixel_that_is_not_finite():
    sky = np.zeros((4, 4), bool)
    sky[0] = True
    rgb = np.full((4, 4, 3), 0.2)
    rgb[0, 0] = np.inf                                # a sky pixel: left out, so the frame meters
    assert math.isclose(S.meter_still(rgb, sky, 30.0), 0.18 / (0.2 + 1e-6), rel_tol=1e-12)
    for bad in (np.inf, np.nan):
        broken = rgb.copy()
        broken[2, 1, 1] = bad
        with pytest.raises(ValueError):
            S.meter_still(broken, sky, 30.0)


def test_meter_tour_smooths_only_consecutive_samples():
    scales = [1.0, 2.0, 2.0]
    run = S.meter_tour(scales, [0.0, 1.0, 2.0], 1.0)
    assert run == AE.smooth(scales, [0.0, 1.0, 2.0], TAU)
    w = 1 - math.exp(-1.0 / TAU)                      # the weight of a new value after 1 s at tau 0.5 s
    assert run[0] == 1.0 and abs(math.log2(run[1]) - w) <= 1e-12
    assert abs(math.log2(run[2]) - (w + w * (1 - w))) <= 1e-12
    assert S.meter_tour(scales, [0.0, 10.0, 20.0], 1.0) == scales
    mixed = [1.0, 2.0, 4.0, 0.5]
    got = S.meter_tour(mixed, [0.0, 1.0, 11.0, 12.0], 1.0)
    assert got == AE.smooth(mixed[:2], [0.0, 1.0], TAU) + AE.smooth(mixed[2:], [11.0, 12.0], TAU)
    assert got[2] == 4.0 and S.meter_tour([], [], 1.0) == []


def test_meter_tour_gap_follows_the_sample_rate():
    scales = [1.0, 8.0]
    at_limit = S.meter_tour(scales, [0.0, 0.75], 2.0)                        # 1.5 / 2 Hz: still consecutive
    assert at_limit == AE.smooth(scales, [0.0, 0.75], TAU) and at_limit[1] < 8.0
    assert S.meter_tour(scales, [0.0, 0.76], 2.0) == scales                   # beyond it: each metered alone
    assert S.meter_tour(scales, [0.0, 1 / 30], 30.0) == AE.smooth(scales, [0.0, 1 / 30], TAU)
    assert S.meter_tour(scales, [0.0, 0.1], 30.0) == scales


@pytest.mark.parametrize("scales, times, hz", [
    ([1.0, 2.0], [0.0], 1.0),                         # lengths differ: zip would drop a sample
    ([1.0, 2.0], [1.0, 0.0], 1.0),                    # the time goes back
    ([1.0, 2.0], [0.0, 0.0], 1.0),                    # two samples at one time
    ([1.0, 2.0], [0.0, float("nan")], 1.0),           # a time that is not finite
    ([1.0, 0.0], [0.0, 1.0], 1.0),                    # a scale that is not positive
    ([1.0, float("inf")], [0.0, 1.0], 1.0),           # a scale that is not finite
    ([1.0, 2.0], [0.0, 1.0], 0.0),                    # no sample rate
    ([1.0, 2.0], [0.0, 1.0], -1.0),
    ([1.0, 2.0], [0.0, 1.0], float("nan")),
])
def test_meter_tour_refuses_malformed_input(scales, times, hz):
    with pytest.raises(ValueError):
        S.meter_tour(scales, times, hz)


def test_code_files_are_the_import_closure():
    assert len(S.CODE_FILES) == len(set(S.CODE_FILES)) and set(S.CODE_FILES) == import_closure("s25_camera.py") == {
        "s25_camera.py", "auto_exposure.py", "camera.py", "encode.py", "jsnum.py", "labels.py", "look.py", "paths.py"}


def test_s25_camera_imports_no_engine():
    assert loaded_on_import("s25_camera", ["pxr", "omni", "isaacsim", "profiles", "readouts"]) == []
