"""M4 Task 13: the D455 depth model (depth_cam.py): its intrinsics, a stereo error that grows with the square of the
depth (2 % RMS at 4 m) and no value outside 0.52 to 6 m."""
import math

import numpy as np

import depth_cam as DC
import profiles
from conftest import loaded_on_import

D455 = profiles.SENSORS["d455"]


def test_rms_at_4m():
    wall = np.full((720, 1280), 4.0, np.float32)
    out = DC.apply(wall, D455, DC.rng(20261210, 0))
    assert out.dtype == np.float32 and out.shape == wall.shape
    rms = math.sqrt(float(np.mean((out.astype(np.float64) - 4.0) ** 2)))
    assert abs(rms / 4.0 / 0.02 - 1.0) <= 0.05
    assert abs(float(DC.sigma(np.array([4.0]))[0]) - 0.08) <= 1e-15


def test_invalid_outside_range():
    z = np.array([[0.51, 6.01, np.nan, np.inf], [0.52, 6.0, 1.0, -np.inf]], np.float32)
    out = DC.apply(z, D455, DC.rng(1, 1))
    assert out[0].tolist() == [0.0, 0.0, 0.0, 0.0] and out[1, 3] == 0.0
    assert np.all(out[1, :3] != 0.0)


def test_depth_repeats():
    z = np.linspace(0.6, 5.9, 5000, dtype=np.float32).reshape(50, 100)
    a = DC.apply(z, D455, DC.rng(3, 7))
    np.testing.assert_array_equal(a, DC.apply(z, D455, DC.rng(3, 7)))
    assert not np.array_equal(a, DC.apply(z, D455, DC.rng(3, 8)))


def test_intrinsics_fov():
    k = DC.intrinsics(D455)
    assert (k["width"], k["height"], k["cx"], k["cy"]) == (1280, 720, 640.0, 360.0) and k["fx"] == k["fy"]
    assert abs(math.degrees(2 * math.atan(640 / k["fx"])) - 87.0) <= 1e-12
    assert abs(math.degrees(2 * math.atan(360 / k["fy"])) - 58.0) <= 2.0


def test_depth_cam_imports_light():
    assert loaded_on_import("depth_cam", ["trajectory", "collision", "states", "parts", "clutter", "frozen", "camera",
                                          "pxr"]) == []
