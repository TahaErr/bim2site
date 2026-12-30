"""Tests of ros2_export.py: message helpers, frame conventions and a small recording read back with rosbags."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ros2_export as X  # noqa: E402
from rosbags.rosbag2 import Reader, StoragePlugin, Writer  # noqa: E402


def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def test_optical_quaternion_maps_axes():
    R = qmat(X.OPTICAL_Q)               # columns: the optical axes in the body frame
    assert np.allclose(R[:, 2], [1, 0, 0])      # optical z = body x (forward)
    assert np.allclose(R[:, 0], [0, -1, 0])     # optical x = body -y (right)
    assert np.allclose(R[:, 1], [0, 0, -1])     # optical y = body -z (down)


@pytest.mark.parametrize("yaw", [0.0, 0.7, -2.5, math.pi])
def test_yaw_quaternion(yaw):
    R = qmat(X.yaw_q(yaw))
    assert math.isclose(math.atan2(R[1, 0], R[0, 0]), math.atan2(math.sin(yaw), math.cos(yaw)), abs_tol=1e-12)
    assert np.allclose(R[:, 2], [0, 0, 1])


def test_rect_box_of_rotated_rectangle():
    a, b, yaw, c = 2.0, 0.5, 0.6, np.array([3.0, -1.0])
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    corners = [c + s * a / 2 * u + r * b / 2 * v for s, r in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    centre, l1, l2, ang = X.rect_box(corners)
    assert np.allclose(centre, c)
    assert sorted([round(l1, 9), round(l2, 9)]) == [b, a]
    d = math.atan2(math.sin(2 * (ang - yaw)), math.cos(2 * (ang - yaw)))   # the box is symmetric under 90 deg turns
    assert min(abs(d), abs(abs(d) - math.pi)) < 1e-9


def test_blank_fills_every_field_and_rejects_unknown_fields():
    m = X.blank("visualization_msgs/msg/Marker", ns="a", id=3)
    assert m.ns == "a" and m.id == 3 and m.points == [] and m.texture.format == ""
    with pytest.raises(KeyError):
        X.blank("std_msgs/msg/String", nonsense=1)


def test_compressed_needs_jpeg():
    with pytest.raises(ValueError):
        X.compressed(0, "f", b"PNG...")


def test_small_recording_reads_back(tmp_path):
    path = tmp_path / "rec"
    jpeg = b"\xff\xd8" + bytes(100) + b"\xff\xd9"

    class Cam:
        fx = fy = 900.0
        cx, cy, k1, k2, p1, p2, width, height = 960.0, 540.0, 0.01, -0.02, 0.0, 0.0, 1920, 1080
    msgs = [("/tf", "tf2_msgs/msg/TFMessage",
             X.blank("tf2_msgs/msg/TFMessage", transforms=[X.tf(X.T0_NS, "map", "base_link", 1, 2, 0, X.yaw_q(0.3))])),
            ("/camera/image/compressed", "sensor_msgs/msg/CompressedImage", X.compressed(X.T0_NS, "view_optical", jpeg)),
            ("/camera/camera_info", "sensor_msgs/msg/CameraInfo", X.camera_info(X.T0_NS, "view_optical", Cam)),
            ("/bim/markers", "visualization_msgs/msg/MarkerArray", X.blank(
                "visualization_msgs/msg/MarkerArray",
                markers=[X.box_marker(X.T0_NS, "t", 0, [(0, 0), (1, 0), (1, 0.5), (0, 0.5)], 3.0, (1, 1, 1, 1)),
                         X.text_marker(X.T0_NS, "x", 0, 0, 0, 3, "hello", (0, 0, 0, 1))]))]
    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as w:
        conns = {t: w.add_connection(t, mt, typestore=X.TS) for t, mt, _ in msgs}
        for t, mt, m in msgs:
            w.write(conns[t], X.T0_NS, X.TS.serialize_cdr(m, mt))
    with Reader(path) as r:
        got = {c.topic: X.TS.deserialize_cdr(raw, c.msgtype) for c, _, raw in r.messages()}
    assert bytes(got["/camera/image/compressed"].data) == jpeg
    assert got["/camera/camera_info"].k[0] == 900.0 and got["/camera/camera_info"].distortion_model == "plumb_bob"
    assert got["/tf"].transforms[0].child_frame_id == "base_link"
    assert got["/bim/markers"].markers[1].text == "hello"
