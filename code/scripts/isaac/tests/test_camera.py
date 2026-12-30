"""Task 5: the camera conversion (camera)."""
import math

import numpy as np
import pytest

import camera as C
import croprule


def points_in_view(pose, rng, n=20):
    """n world points (n, 3) that the browser's camera at pose sees inside the image, 2 to 40 m ahead: pixel positions
    uniform over the 1920 x 1080 image and depths along the optical axis uniform in [2, 40] m, back-projected with the
    frozen pinhole croprule.Camera() and croprule.cam_matrix of the pose (not with camera.py)."""
    cam = croprule.Camera()
    R = croprule.cam_matrix(math.radians(pose["yaw_deg"]), math.radians(pose["pitch_deg"]),
                            math.radians(pose["roll_deg"]))
    u, v, depth = rng.uniform(0, cam.width, n), rng.uniform(0, cam.height, n), rng.uniform(2, 40, n)
    Xc = np.column_stack([(u - cam.cx) / cam.fx * depth, (v - cam.cy) / cam.fy * depth, depth])
    return np.array([pose["x"], pose["y"], pose["z"]], float) + Xc @ R     # rows of R: right, down, forward


def test_lens_matches_browser_fov():
    lens = C.usd_lens()
    hfov = math.degrees(2 * math.atan(lens["horizontalAperture"] / (2 * lens["focalLength"])))
    vfov = math.degrees(2 * math.atan(lens["verticalAperture"] / (2 * lens["focalLength"])))
    assert abs(hfov - 89.0002) < 1e-4 and abs(vfov - 57.8649) < 1e-4
    assert lens["horizontalApertureOffset"] == lens["verticalApertureOffset"] == 0.0 and lens["clippingRange"] == (0.05, 4000.0)

def test_camera_matrix_axes():
    M = C.usd_camera_matrix({"x": 1, "y": 2, "z": 3, "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0})
    assert np.allclose(np.array([0, 0, -1, 0]) @ M, [1, 0, 0, 0])      # looks along +x
    assert np.allclose(np.array([0, 1, 0, 0]) @ M, [0, 0, 1, 0])       # up is +z
    assert np.allclose(np.array([1, 0, 0, 0]) @ M, [0, -1, 0, 0])      # right is -y
    assert np.allclose(M[3], [1, 2, 3, 1])

def test_projection_matches_croprule():
    rng = np.random.default_rng(7)
    for _ in range(200):
        pose = {"x": rng.uniform(0, 76), "y": rng.uniform(0, 65), "z": rng.uniform(0, 30),
                "yaw_deg": rng.uniform(-180, 180), "pitch_deg": rng.uniform(-10, 60), "roll_deg": rng.uniform(-5, 5)}
        X = points_in_view(pose, rng, n=20)            # helper: points 2 to 40 m ahead inside the image
        uv_usd = C.project_usd(C.usd_camera_matrix(pose), C.usd_lens(), X)
        assert np.abs(uv_usd - C.project_browser(pose, X)).max() < 1e-6

def test_intrinsics_checked():
    with pytest.raises(ValueError):
        C.pose_of({"camera": {"pose": {}, "intrinsics": dict(C.INTRINSICS, fx=900.0)}})
    for bad in (dict(C.INTRINSICS, fy=900.0), dict(C.INTRINSICS, cx=950.0)):
        with pytest.raises(ValueError):
            C.usd_lens(bad)


# Beyond the brief's list: fixed pixels for a yaw, a pitch and a roll (the two projections above share the pose's
# angle conversion, so comparing them cannot catch a fault in it), the lens's exact keys and values (Task 9 sets them
# as USD camera attributes), and pose_of's result and check_intrinsics' rules on the form meta.json stores (int
# width, height, cx and cy), with the 1e-9 tolerance, missing and extra keys, NaN, a string and no dict.

def test_known_points_project_to_known_pixels():
    # (yaw, pitch, roll) in degrees, the point's offset from the camera (m) and its pixel: 976.9 x 1/10 = 97.69 and
    # 976.9 x 0.5/10 = 48.845 px from the centre (960, 540)
    cases = [((90.0, 0.0, 0.0), [1.0, 10.0, -0.5], [960 + 97.69, 540 + 48.845]),   # looks along +y
             ((0.0, 45.0, 0.0), [10.0, 0.0, -10.0], [960.0, 540.0]),               # nose down: on the optical axis
             ((0.0, 0.0, 90.0), [10.0, 0.0, -1.0], [960 + 97.69, 540.0])]          # the camera's right side down
    for (yaw, pitch, roll), offset, uv in cases:
        pose = {"x": 1.0, "y": 2.0, "z": 3.0, "yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll}
        X = np.array([[1.0, 2.0, 3.0]]) + offset
        M = C.usd_camera_matrix(pose)
        assert M.dtype == np.float64 and M.shape == (4, 4)
        assert np.allclose(C.project_browser(pose, X), [uv], rtol=0, atol=1e-9), (yaw, pitch, roll)
        assert np.allclose(C.project_usd(M, C.usd_lens(), X), [uv], rtol=0, atol=1e-9), (yaw, pitch, roll)

def test_lens_values():
    lens = C.usd_lens()
    assert set(lens) == {"focalLength", "horizontalAperture", "verticalAperture", "horizontalApertureOffset",
                         "verticalApertureOffset", "clippingRange", "projection"}
    assert lens["horizontalAperture"] == C.H_APERTURE == 20.955 and lens["projection"] == "perspective"
    assert math.isclose(lens["focalLength"], 20.955 * 976.9 / 1920, rel_tol=1e-12)
    assert math.isclose(lens["verticalAperture"], 20.955 * 1080 / 1920, rel_tol=1e-12)
    assert (C.NEAR, C.FAR) == (0.05, 4000.0)
    half = C.usd_lens(dict(C.INTRINSICS, fx=488.45, fy=488.45))       # fx halved: half the focal length
    assert math.isclose(half["focalLength"], lens["focalLength"] / 2, rel_tol=1e-12)
    with pytest.raises(ValueError):
        C.usd_lens(dict(C.INTRINSICS, cy=541.0))

def test_pose_of_and_check_intrinsics():
    pose = {"x": 30.0, "y": 20.0, "z": 6.4, "h": 1.5, "yaw_deg": 10.0, "pitch_deg": 5.0, "roll_deg": 0.0}
    stored = {"width": 1920, "height": 1080, "fx": 976.9, "fy": 976.9, "cx": 960, "cy": 540}     # as meta.json has it
    assert C.pose_of({"camera": {"pose": pose, "intrinsics": stored}}) == pose
    C.check_intrinsics(dict(C.INTRINSICS, fx=976.9 + 5e-10))
    no_cy = {k: v for k, v in C.INTRINSICS.items() if k != "cy"}
    for bad in (dict(C.INTRINSICS, fx=976.9 + 2e-9), dict(C.INTRINSICS, width=1921), dict(C.INTRINSICS, cy=math.nan),
                dict(C.INTRINSICS, fx="976.9"), dict(C.INTRINSICS, k1=0.0), no_cy, None):
        with pytest.raises(ValueError):
            C.check_intrinsics(bad)
    with pytest.raises(ValueError):
        C.pose_of({"camera": {"pose": pose}})                          # no intrinsics
