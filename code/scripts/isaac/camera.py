"""The browser's camera as a USD camera: the crop-rule pose and the intrinsics to a camera transform and a lens.

The browser's camera (datagen_math.js; croprule.Camera() is its pinhole model) has 1920 x 1080 pixels, fx = fy = 976.9,
the principal point (960, 540) at the image centre, no distortion, near 0.05 m and far 4000 m. A pose {x, y, z,
yaw_deg, pitch_deg, roll_deg} puts the camera at (x, y, z) with the rotation croprule.cam_matrix (rows right, down,
forward). Pixels run u right and v down; the pixel in column i and row j has its centre at (i + 0.5, j + 0.5).

A USD camera looks down its local -z, with +x right and +y up. usd_camera_matrix writes a pose as a 4 x 4 matrix in
Gf.Matrix4d's row-vector layout: a camera-local point p maps to p @ M, so the rows are the camera's x, y and z axes in
the world and then its position. usd_lens gives the camera attributes: the horizontal aperture H_APERTURE and the focal
length that keeps the browser's field of view. Kit supports square pixels only and the lens has no aperture offsets,
so usd_lens refuses fx != fy and a principal point off the image centre. project_usd and project_browser project
world points through the two cameras; the tests require them to agree.

Besides math, it imports numpy, paths and then croprule only (no pxr), so the Isaac environment can import it.
"""
from __future__ import annotations

import math

import numpy as np

import paths  # noqa: F401  (first: it puts scripts/cmp728 on sys.path)
import croprule  # frozen CMP 728 code, imported read-only; needs paths first

INTRINSICS = {"width": 1920, "height": 1080, "fx": 976.9, "fy": 976.9, "cx": 960.0, "cy": 540.0}
NEAR = 0.05                                    # the browser's clipping planes (m)
FAR = 4000.0
H_APERTURE = 20.955                            # the USD camera's horizontal aperture


def check_intrinsics(intr: dict) -> None:
    """ValueError unless intr has exactly the keys of INTRINSICS and every value equals INTRINSICS within 1e-9."""
    if not isinstance(intr, dict) or set(intr) != set(INTRINSICS):
        raise ValueError(f"camera intrinsics {intr!r}: expected exactly the keys {sorted(INTRINSICS)}")
    for key, expected in INTRINSICS.items():
        value = intr[key]
        if not (isinstance(value, (int, float)) and abs(value - expected) <= 1e-9):    # also refuses NaN
            raise ValueError(f"camera intrinsics {key} = {value!r}, expected {expected!r} (the browser's camera)")


def pose_of(meta: dict) -> dict:
    """meta["camera"]["pose"] of a frame's meta.json, after check_intrinsics of meta["camera"]["intrinsics"]
    (ValueError when they are missing or differ from INTRINSICS)."""
    cam = meta["camera"]
    check_intrinsics(cam.get("intrinsics"))
    return cam["pose"]


def usd_camera_matrix(pose: dict) -> np.ndarray:
    """The camera transform of a pose {x, y, z, yaw_deg, pitch_deg, roll_deg}: 4 x 4 float64 in Gf.Matrix4d's
    row-vector layout, rows right, up and back (the camera's x, y and z axes) and then the position (x, y, z)."""
    R = croprule.cam_matrix(math.radians(pose["yaw_deg"]), math.radians(pose["pitch_deg"]),
                            math.radians(pose["roll_deg"]))
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = R[0], -R[1], -R[2]   # USD camera: x right, y up, looks down -z
    M[3, :3] = (pose["x"], pose["y"], pose["z"])
    return M


def usd_lens(intr: dict = INTRINSICS) -> dict:
    """The USD camera attributes of a pinhole camera {width, height, fx, fy, cx, cy}: focalLength = H_APERTURE x fx /
    width, horizontalAperture H_APERTURE and verticalAperture = H_APERTURE x height / width keep both fields of view;
    the aperture offsets are 0, clippingRange is (NEAR, FAR) and projection "perspective". ValueError when fx != fy
    (Kit supports square pixels only) or the principal point (cx, cy) is off the image centre (width / 2,
    height / 2)."""
    if intr["fx"] != intr["fy"]:
        raise ValueError(f"fx {intr['fx']!r} != fy {intr['fy']!r}: Kit supports square pixels only")
    if (intr["cx"], intr["cy"]) != (intr["width"] / 2, intr["height"] / 2):
        raise ValueError(f"principal point ({intr['cx']!r}, {intr['cy']!r}) is off the image centre "
                         f"({intr['width'] / 2}, {intr['height'] / 2})")
    return {"focalLength": H_APERTURE * intr["fx"] / intr["width"], "horizontalAperture": H_APERTURE,
            "verticalAperture": H_APERTURE * intr["height"] / intr["width"], "horizontalApertureOffset": 0.0,
            "verticalApertureOffset": 0.0, "clippingRange": (NEAR, FAR), "projection": "perspective"}


def project_usd(matrix: np.ndarray, lens: dict, X: np.ndarray) -> np.ndarray:
    """Pixel positions (n, 2), u right and v down, of world points X (n, 3) in front of a USD camera with the
    transform matrix (usd_camera_matrix's layout) and the attributes lens, on an image of INTRINSICS' width and
    height. X goes to camera-local (xl, yl, zl) with the inverse of the matrix; then u = width / 2 + focalLength x
    xl / -zl / horizontalAperture x width and v = height / 2 - focalLength x yl / -zl / verticalAperture x height.
    The aperture offsets are taken as 0, as usd_lens gives them."""
    width, height = INTRINSICS["width"], INTRINSICS["height"]
    X = np.asarray(X, dtype=np.float64)
    local = np.column_stack([X, np.ones(len(X))]) @ np.linalg.inv(matrix)
    xl, yl, zl = local[:, 0], local[:, 1], local[:, 2]
    focal = lens["focalLength"]
    u = width / 2 + focal * xl / -zl / lens["horizontalAperture"] * width
    v = height / 2 - focal * yl / -zl / lens["verticalAperture"] * height
    return np.column_stack([u, v])


def project_browser(pose: dict, X: np.ndarray) -> np.ndarray:
    """Pixel positions (n, 2) of world points X (n, 3) as the browser projects them: the frozen pinhole
    croprule.Camera() applied to the camera coordinates croprule.cam_matrix(...) @ (X - C), with C = (x, y, z)."""
    R = croprule.cam_matrix(math.radians(pose["yaw_deg"]), math.radians(pose["pitch_deg"]),
                            math.radians(pose["roll_deg"]))
    centre = np.array([pose["x"], pose["y"], pose["z"]], dtype=np.float64)
    return croprule.Camera().project((R @ (np.asarray(X, dtype=np.float64) - centre).T).T)
