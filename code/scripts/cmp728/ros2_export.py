"""CMP 728: the robot tours as ROS 2 recordings (rosbag2 with MCAP storage) for Foxglove, RViz2 and PlotJuggler.

One recording per floor and tour, written with the rosbags library (rosbag2 version 9, MCAP storage, ROS 2 Jazzy
message definitions, CDR), so no ROS installation is needed to write the files or to open them in Foxglove:
    work/out/cmp728/ros2/v<N>/<kat1|kat2>_tour<k>/<kat1|kat2>_tour<k>.mcap  (+ metadata.yaml for `ros2 bag play`)
plus work/out/cmp728/ros2/v<N>/export.json (inputs with sha256, message counts per recording and topic) and README.md.

Inputs (read only): real/tours.json and the trajectories it names; real/crops_manifest.csv; the answers of one
classifier on the real crops, by default preds/noise/appearance_seed0.csv (the 2.5D appearance head, seed 0, crops cut
with localization noise; the crop variant follows the folder name); the floor geometry from site_geom.py; the camera
model from croprule.load_camera. No label is read. The real frames and crops are copied into the recording as JPEG
bytes and never decoded; nothing about their content is printed.

Frames (REP 103 axes). map: the site plan frame of robot.py (metres, z up, yaw counter-clockwise from +x).
base_link: the robot, x forward, from the 20 Hz trajectory; it is the simulator's exact pose, so there is no odom
frame and /odom is given in map. camera_link: 1.43 m above base_link, looking along x (the 3D simulator's vehicle
camera height, a nominal value). view_<column>: the plan position and heading of the real frame the robot took at that
column, at the same nominal height and with no pitch or roll, published on /tf_static when the frame is taken (a
growing latched message), so each frame keeps its own pose. *_optical frames: z forward, x right, y down. Each image
carries frame_id view_<column>_optical. The BIM markers show the floor's 51 targets (columns and shear walls) and the
core walls drawn 3.0 m high (a nominal display height), and the slab outline and openings at floor level; nothing
above the floor is drawn.

Topics:
  /tf, /tf_static                tf2_msgs/msg/TFMessage            map->base_link at 20 Hz; static base_link->
                                                                    camera_link->camera_optical, and map->view_<c>->
                                                                    view_<c>_optical added at each capture
  /odom                          nav_msgs/msg/Odometry             pose in map and the speed over the last step
  /cmd_vel                       geometry_msgs/msg/Twist           the command that starts at that row (zero at the end)
  /robot/path                    nav_msgs/msg/Path                 the path driven so far (1 pose per second), every 5 s
  /robot/goal                    geometry_msgs/msg/PoseStamped     each capture goal when the robot sets off
  /camera/image/compressed       sensor_msgs/msg/CompressedImage   the real frame taken at each capture
  /camera/camera_info            sensor_msgs/msg/CameraInfo        the floor's camera model, with each frame
  /inspection/crop/compressed    sensor_msgs/msg/CompressedImage   the column crop given to the classifier
  /inspection/probabilities      std_msgs/msg/Float32MultiArray    p(starter bars), p(formwork), p(concrete)
  /inspection/result             std_msgs/msg/String               JSON: column, answer, probabilities, timing
  /bim/markers                   visualization_msgs/msg/MarkerArray floor geometry and the robot body, every 5 s
  /inspection/markers            visualization_msgs/msg/MarkerArray the answers so far, at each capture and every 5 s
Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/ros2_export.py --version N [--preds preds/noise/appearance_seed0.csv]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import sys

import numpy as np
from rosbags.interfaces import Nodetype
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import croprule  # noqa: E402
import site_geom  # noqa: E402

ROOT = croprule.ROOT
W = os.path.join(ROOT, "work", "out", "cmp728")
TOURS = os.path.join(W, "real", "tours.json")
MANIFEST = os.path.join(W, "real", "crops_manifest.csv")
DEFAULT_PREDS = os.path.join(W, "preds", "noise", "appearance_seed0.csv")
OUT_BASE = os.path.join(W, "ros2")

TS = get_typestore(Stores.ROS2_JAZZY)
T0_NS = int(dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc).timestamp()) * 10 ** 9   # recording clock origin
CAM_Z = 1.43              # nominal camera height above the floor (the 3D simulator's vehicle camera)
ELEMENT_H = 3.0           # nominal display height of the columns, shear walls and core walls
PATH_EVERY_S = 1.0        # one path pose per second of driving
REPEAT_S = 5.0            # /robot/path, /bim/markers and /inspection/markers are published again every 5 s
ANSWER_PAD = 0.02         # the answer box is 2 cm wider on each side than the target box under it
CLASSES = ("starter_bars", "formwork", "concrete")
CLASS_TEXT = {"starter_bars": "starter bars", "formwork": "formwork", "concrete": "concrete"}
# colours that read on the dark default backgrounds of Foxglove and RViz2
CLASS_RGBA = {"starter_bars": (0.88, 0.42, 0.16, 0.95), "formwork": (0.96, 0.78, 0.22, 0.95),
              "concrete": (0.36, 0.62, 0.88, 0.95)}
TARGET_RGBA = (0.86, 0.87, 0.89, 0.15)
CORE_RGBA = (0.62, 0.64, 0.68, 0.5)
SLAB_RGBA = (0.80, 0.80, 0.80, 1.0)
OPENING_RGBA = (0.85, 0.35, 0.80, 1.0)      # magenta, apart from the answer colours
TEXT_RGBA = (0.95, 0.95, 0.95, 1.0)
NOT_REACHED_RGBA = (0.70, 0.70, 0.70, 1.0)
OPTICAL_Q = (-0.5, 0.5, -0.5, 0.5)   # x, y, z, w: body (x fwd, y left, z up) -> optical (z fwd, x right, y down)
NP = {"bool": np.bool_, "byte": np.uint8, "char": np.uint8, "int8": np.int8, "uint8": np.uint8, "int16": np.int16,
      "uint16": np.uint16, "int32": np.int32, "uint32": np.uint32, "int64": np.int64, "uint64": np.uint64,
      "float32": np.float32, "float64": np.float64}


# ------------------------------------------------------------------ message helpers
def _blank_of(desc):
    kind, det = desc
    if kind == Nodetype.BASE:
        t = det[0]
        return "" if t == "string" else False if t == "bool" else 0.0 if t.startswith("float") else 0
    if kind == Nodetype.NAME:
        return blank(det)
    sub, n = det
    if sub[0] == Nodetype.BASE and sub[1][0] in NP:
        return np.zeros(n if kind == Nodetype.ARRAY else 0, dtype=NP[sub[1][0]])
    return [_blank_of(sub) for _ in range(n)] if kind == Nodetype.ARRAY else []


def blank(msgtype: str, **over):
    """A message of msgtype with every field at its zero value, then the given fields."""
    _, fields = TS.fielddefs[msgtype]
    kw = {name: _blank_of(desc) for name, desc in fields}
    unknown = set(over) - set(kw)
    if unknown:
        raise KeyError(f"{msgtype} has no field {sorted(unknown)}")
    kw.update(over)
    return TS.types[msgtype](**kw)


def stamp(t_ns: int):
    return blank("builtin_interfaces/msg/Time", sec=int(t_ns // 10 ** 9), nanosec=int(t_ns % 10 ** 9))


def header(t_ns: int, frame: str):
    return blank("std_msgs/msg/Header", stamp=stamp(t_ns), frame_id=frame)


def yaw_q(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def quat(q):
    return blank("geometry_msgs/msg/Quaternion", x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))


def vec3(x=0.0, y=0.0, z=0.0, t="geometry_msgs/msg/Vector3"):
    return blank(t, x=float(x), y=float(y), z=float(z))


def pose(x, y, z, q):
    return blank("geometry_msgs/msg/Pose", position=vec3(x, y, z, "geometry_msgs/msg/Point"), orientation=quat(q))


def tf(t_ns, parent, child, x, y, z, q):
    return blank("geometry_msgs/msg/TransformStamped", header=header(t_ns, parent), child_frame_id=child,
                 transform=blank("geometry_msgs/msg/Transform", translation=vec3(x, y, z), rotation=quat(q)))


def rgba(c):
    return blank("std_msgs/msg/ColorRGBA", r=float(c[0]), g=float(c[1]), b=float(c[2]), a=float(c[3]))


def marker(t_ns, frame, ns, mid, mtype, **kw):
    return blank("visualization_msgs/msg/Marker", header=header(t_ns, frame), ns=ns, id=int(mid), type=int(mtype),
                 action=0, **kw)


class M:
    """visualization_msgs/msg/Marker type constants."""
    ARROW = 0
    CUBE = 1
    CYLINDER = 3
    LINE_STRIP = 4
    TEXT_VIEW_FACING = 9


def rect_box(corners):
    """Centre, length, width and yaw of the minimum rotated rectangle around a footprint."""
    rr = np.asarray(Polygon(np.asarray(corners, float)).minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = rr[1] - rr[0], rr[2] - rr[1]
    return rr.mean(axis=0), float(np.hypot(*e1)), float(np.hypot(*e2)), float(math.atan2(e1[1], e1[0]))


def box_marker(t_ns, ns, mid, corners, height, color, frame="map", pad=0.0):
    c, a, b, yaw = rect_box(corners)
    return marker(t_ns, frame, ns, mid, M.CUBE, pose=pose(c[0], c[1], height / 2.0, yaw_q(yaw)),
                  scale=vec3(max(a, 0.02) + 2 * pad, max(b, 0.02) + 2 * pad, height), color=rgba(color))


def outline_marker(t_ns, ns, mid, poly, color, width=0.05, z=0.01, frame="map"):
    pts = [vec3(p[0], p[1], z, "geometry_msgs/msg/Point") for p in np.asarray(poly, float)]
    if pts:
        pts.append(pts[0])
    return marker(t_ns, frame, ns, mid, M.LINE_STRIP, pose=pose(0, 0, 0, (0, 0, 0, 1)), scale=vec3(width, 0, 0),
                  color=rgba(color), points=pts)


def text_marker(t_ns, ns, mid, x, y, z, text, color, size=0.32, frame="map"):
    return marker(t_ns, frame, ns, mid, M.TEXT_VIEW_FACING, pose=pose(x, y, z, (0, 0, 0, 1)),
                  scale=vec3(0, 0, size), color=rgba(color), text=text)


def compressed(t_ns, frame, data: bytes):
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG file")
    return blank("sensor_msgs/msg/CompressedImage", header=header(t_ns, frame), format="jpeg",
                 data=np.frombuffer(data, dtype=np.uint8).copy())


def camera_info(t_ns, frame, cam):
    k = np.array([cam.fx, 0, cam.cx, 0, cam.fy, cam.cy, 0, 0, 1], dtype=np.float64)
    p = np.array([cam.fx, 0, cam.cx, 0, 0, cam.fy, cam.cy, 0, 0, 0, 1, 0], dtype=np.float64)
    return blank("sensor_msgs/msg/CameraInfo", header=header(t_ns, frame), height=cam.height, width=cam.width,
                 distortion_model="plumb_bob", d=np.array([cam.k1, cam.k2, cam.p1, cam.p2, 0.0], dtype=np.float64),
                 k=k, r=np.eye(3, dtype=np.float64).ravel(), p=p)


def latched_qos():
    """Transient-local QoS for the static and marker topics, so a late subscriber of `ros2 bag play` gets them.
    Stops when this rosbags version has another Qos layout, because the README asks RViz2 users for Transient Local."""
    from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability, QosTime
    zero = QosTime(0, 0)
    return [Qos(QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE, QosDurability.TRANSIENT_LOCAL, zero, zero,
                QosLiveliness.AUTOMATIC, zero, False)]


# ------------------------------------------------------------------ inputs
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(abs_path(p), ROOT).replace("\\", "/")


def abs_path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def geometry_inputs():
    """The files site_geom and croprule.load_camera read, for the record."""
    return [croprule.SHEET, site_geom.PLAN_K3, site_geom.DECLARED_S4A, croprule.SFM["1d"], croprule.SFM["2d"]]


def load_inputs(preds_path):
    tours = json.load(open(TOURS, encoding="utf-8"))
    variant = os.path.basename(os.path.dirname(preds_path))
    if variant not in ("noise", "zero"):
        sys.exit("the predictions must sit in preds/noise/ or preds/zero/")
    crops = {}
    for r in csv.DictReader(open(MANIFEST, encoding="utf-8")):
        if r["variant"] == variant:
            crops[(r["floor"], int(r["tour"]), r["column_id"])] = r
    preds = {}
    for r in csv.DictReader(open(preds_path, encoding="utf-8")):
        preds[r["crop_id"]] = r
    return tours, variant, crops, preds


def view_frame(key):
    return f"view_{key}"


# ------------------------------------------------------------------ one recording
def captures_of(floor, k, tour, t, x, y, psi, variant, crops, preds):
    """The captured columns in time order, each checked against the tour file, the manifest and the answers."""
    code = site_geom.FLOORS[floor]["code"]
    caps, unreachable = [], []
    for c in tour["columns"].values():
        key = c["key"]                                     # the bare target key, as site_geom.elements() keys it
        if c["status"] != "captured":
            unreachable.append(key)
            continue
        i1 = int(c["traj_slice"][1])                       # robot.py: the last row of the leg holds the reached pose
        if not 0 <= i1 < len(t):
            raise ValueError(f"{floor} tour {k} {key}: capture row outside the trajectory")
        rx, ry, rpsi = c["reached"]
        if math.hypot(x[i1] - rx, y[i1] - ry) > 1e-3 or abs(wrap(psi[i1] - math.radians(rpsi))) > 1e-6:
            raise ValueError(f"{floor} tour {k} {key}: the trajectory does not hold the reached pose")
        row = crops.get((floor, k, f"{code}_{key}"))
        if row is None:
            raise KeyError(f"no {variant} crop for {floor} tour {k} {code}_{key}")
        if row["frame"] != c["frame"] or os.path.basename(row["frame_path"]) != row["frame"]:
            raise ValueError(f"{floor} tour {k} {key}: the manifest frame is not the tour's frame")
        pr = preds.get(row["crop_id"])
        if pr is None:
            raise KeyError(f"no answer for crop {row['crop_id']}")
        p = [float(pr[f"p_{c_}"]) for c_ in CLASSES]
        if pr["pred"] not in CLASSES:
            raise ValueError(f"unknown answer class {pr['pred']}")
        caps.append({"t_ns": T0_NS + int(round(float(t[i1]) * 1e9)), "row_i": i1, "key": key, "c": c, "row": row,
                     "p": p, "answer": pr["pred"]})
    caps.sort(key=lambda d: d["t_ns"])
    return caps, unreachable


def write_tour(path, floor, k, tour, variant, crops, preds, cam, model_name):
    traj = np.load(abs_path(tour["trajectory"]["path"]), allow_pickle=False)
    t, x, y, psi, v, w = (traj[n] for n in ("t", "x", "y", "psi", "v", "omega"))
    elements = site_geom.elements()
    caps, unreachable = captures_of(floor, k, tour, t, x, y, psi, variant, crops, preds)
    counts = {}
    latched = latched_qos()
    t_end = float(t[-1])
    repeats = [T0_NS + int(round(s * 1e9)) for s in np.arange(0.0, t_end + 1e-9, REPEAT_S)]
    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as wr:
        conns = {}

        def conn(topic, msgtype, qos=()):
            conns[topic] = (wr.add_connection(topic, msgtype, typestore=TS, offered_qos_profiles=qos), msgtype)

        for topic, msgtype in (("/tf", "tf2_msgs/msg/TFMessage"), ("/odom", "nav_msgs/msg/Odometry"),
                               ("/cmd_vel", "geometry_msgs/msg/Twist"), ("/robot/path", "nav_msgs/msg/Path"),
                               ("/robot/goal", "geometry_msgs/msg/PoseStamped"),
                               ("/camera/image/compressed", "sensor_msgs/msg/CompressedImage"),
                               ("/camera/camera_info", "sensor_msgs/msg/CameraInfo"),
                               ("/inspection/crop/compressed", "sensor_msgs/msg/CompressedImage"),
                               ("/inspection/probabilities", "std_msgs/msg/Float32MultiArray"),
                               ("/inspection/result", "std_msgs/msg/String")):
            conn(topic, msgtype)
        for topic, msgtype in (("/tf_static", "tf2_msgs/msg/TFMessage"),
                               ("/bim/markers", "visualization_msgs/msg/MarkerArray"),
                               ("/inspection/markers", "visualization_msgs/msg/MarkerArray")):
            conn(topic, msgtype, latched)
        events = []                                      # (t_ns, order, topic, message)

        def put(t_ns, topic, msg, order=1):
            events.append((int(t_ns), order, topic, msg))

        # static frames: the robot's camera from the start, each capture's view frame from its capture on
        statics = [tf(T0_NS, "base_link", "camera_link", 0.0, 0.0, CAM_Z, (0, 0, 0, 1)),
                   tf(T0_NS, "camera_link", "camera_optical", 0.0, 0.0, 0.0, OPTICAL_Q)]
        put(T0_NS, "/tf_static", blank("tf2_msgs/msg/TFMessage", transforms=list(statics)), order=0)
        for cp in caps:
            vx, vy, vpsi = cp["c"]["view_pose"]
            vf = view_frame(cp["key"])
            statics += [tf(cp["t_ns"], "map", vf, vx, vy, CAM_Z, yaw_q(math.radians(vpsi))),
                        tf(cp["t_ns"], vf, vf + "_optical", 0.0, 0.0, 0.0, OPTICAL_Q)]
            put(cp["t_ns"], "/tf_static", blank("tf2_msgs/msg/TFMessage", transforms=list(statics)), order=0)

        def bim(t_ns):
            ms = []
            for i, (key, e) in enumerate(elements.items()):
                ms.append(box_marker(t_ns, "targets", i, e["corners"], ELEMENT_H, TARGET_RGBA))
            for i, cw in enumerate(site_geom.core_walls()):
                ms.append(box_marker(t_ns, "core_walls", i, cw, ELEMENT_H, CORE_RGBA))
            ms.append(outline_marker(t_ns, "slab_outline", 0, site_geom.slab_outline(floor), SLAB_RGBA))
            for i, op in enumerate(site_geom.openings()):
                ms.append(outline_marker(t_ns, "openings", i, op, OPENING_RGBA))
            ms.append(marker(t_ns, "base_link", "robot", 0, M.CYLINDER, pose=pose(0, 0, 0.2, (0, 0, 0, 1)),
                             scale=vec3(0.6, 0.6, 0.4), color=rgba((0.16, 0.30, 0.55, 0.9)), frame_locked=True))
            ms.append(marker(t_ns, "base_link", "robot", 1, M.ARROW, pose=pose(0, 0, 0.45, (0, 0, 0, 1)),
                             scale=vec3(0.6, 0.08, 0.08), color=rgba((0.95, 0.95, 0.95, 1.0)), frame_locked=True))
            return blank("visualization_msgs/msg/MarkerArray", markers=ms)

        for tn in repeats:
            put(tn, "/bim/markers", bim(tn), order=0)

        # the drive at 20 Hz; /cmd_vel at row i is the command of the step from row i to row i + 1
        step = max(1, int(round(PATH_EVERY_S / float(np.median(np.diff(t))))))
        path_poses = []
        next_path = 0.0
        n = len(t)
        for i in range(n):
            tn = T0_NS + int(round(float(t[i]) * 1e9))
            q = yaw_q(float(psi[i]))
            put(tn, "/tf", blank("tf2_msgs/msg/TFMessage", transforms=[tf(tn, "map", "base_link", x[i], y[i], 0, q)]),
                order=0)
            put(tn, "/odom", blank("nav_msgs/msg/Odometry", header=header(tn, "map"), child_frame_id="base_link",
                                   pose=blank("geometry_msgs/msg/PoseWithCovariance", pose=pose(x[i], y[i], 0, q)),
                                   twist=blank("geometry_msgs/msg/TwistWithCovariance", twist=blank(
                                       "geometry_msgs/msg/Twist", linear=vec3(v[i]), angular=vec3(0, 0, w[i])))))
            vn, wn = (float(v[i + 1]), float(w[i + 1])) if i + 1 < n else (0.0, 0.0)
            put(tn, "/cmd_vel", blank("geometry_msgs/msg/Twist", linear=vec3(vn), angular=vec3(0, 0, wn)))
            if i % step == 0 or i == n - 1:
                path_poses.append(blank("geometry_msgs/msg/PoseStamped", header=header(tn, "map"),
                                        pose=pose(x[i], y[i], 0, q)))
            if float(t[i]) >= next_path or i == n - 1:
                put(tn, "/robot/path", blank("nav_msgs/msg/Path", header=header(tn, "map"), poses=list(path_poses)))
                next_path += REPEAT_S

        # goals, captures and answers
        frame_sha = {}
        for cp in caps:
            c, row, p, key, t_cap = cp["c"], cp["row"], cp["p"], cp["key"], cp["t_ns"]
            t_go = T0_NS + int(round(float(c["t_start_s"]) * 1e9))
            gx, gy, gpsi = c["goal"]
            put(t_go, "/robot/goal", blank("geometry_msgs/msg/PoseStamped", header=header(t_go, "map"),
                                          pose=pose(gx, gy, 0, yaw_q(math.radians(gpsi)))))
            vf = view_frame(key) + "_optical"
            frame_bytes = open(abs_path(row["frame_path"]), "rb").read()
            frame_sha[key] = hashlib.sha256(frame_bytes).hexdigest()          # a record of the bytes, never decoded
            crop_bytes = open(abs_path(row["crop_path"]), "rb").read()
            if hashlib.sha256(crop_bytes).hexdigest() != row["sha256"]:
                raise ValueError(f"crop {row['crop_id']} does not match its manifest sha256")
            put(t_cap, "/camera/image/compressed", compressed(t_cap, vf, frame_bytes))
            put(t_cap, "/camera/camera_info", camera_info(t_cap, vf, cam))
            put(t_cap, "/inspection/crop/compressed", compressed(t_cap, vf, crop_bytes))
            dim = blank("std_msgs/msg/MultiArrayDimension", label="class: starter_bars, formwork, concrete", size=3,
                        stride=3)
            put(t_cap, "/inspection/probabilities", blank(
                "std_msgs/msg/Float32MultiArray", layout=blank("std_msgs/msg/MultiArrayLayout", dim=[dim]),
                data=np.array(p, dtype=np.float32)))
            result = {"floor": floor, "tour": k, "column": key, "answer": cp["answer"],
                      "p": dict(zip(CLASSES, [round(v_, 4) for v_ in p])), "model": model_name,
                      "crop_variant": variant, "frame": row["frame"], "t_capture_s": round(float(t[cp["row_i"]]), 2),
                      "goal_to_reached_m": round(float(np.hypot(c["reached"][0] - gx, c["reached"][1] - gy)), 3),
                      "reached_to_view_m": round(float(c["pos_diff_m"]), 3),
                      "head_to_view_deg": round(float(c["head_diff_deg"]), 2),
                      "crop_noise": {"dx_m": float(row["noise_dx"]), "dy_m": float(row["noise_dy"]),
                                     "dpsi_deg": float(row["noise_dpsi_deg"])}}
            put(t_cap, "/inspection/result", blank("std_msgs/msg/String", data=json.dumps(result)))

        # the answers so far: at each capture and every 5 s, so a late viewer or a seek finds them
        for tn in sorted(set(repeats) | {cp["t_ns"] for cp in caps}):
            done = [cp for cp in caps if cp["t_ns"] <= tn]
            ms = []
            for j, cp in enumerate(done):
                e = elements[cp["key"]]
                ms.append(box_marker(tn, "answers", j, e["corners"], ELEMENT_H + 0.02, CLASS_RGBA[cp["answer"]],
                                     pad=ANSWER_PAD))
                ms.append(text_marker(tn, "answer_text", j, e["center"][0], e["center"][1], ELEMENT_H + 0.45,
                                      f"{cp['key']}: {CLASS_TEXT[cp['answer']]} {max(cp['p']):.2f}", TEXT_RGBA))
            for j, kk in enumerate(unreachable):
                e = elements[kk]
                ms.append(text_marker(tn, "not_reached", j, e["center"][0], e["center"][1], ELEMENT_H + 0.45,
                                      f"{kk}: not reached", NOT_REACHED_RGBA))
            put(tn, "/inspection/markers", blank("visualization_msgs/msg/MarkerArray", markers=ms), order=2)

        events.sort(key=lambda e: (e[0], e[1]))
        for t_ns, _, topic, msg in events:
            cn, msgtype = conns[topic]
            wr.write(cn, t_ns, TS.serialize_cdr(msg, msgtype))
            counts[topic] = counts.get(topic, 0) + 1
    return {"captures": len(caps), "not_reached": len(unreachable), "duration_s": round(t_end, 2),
            "messages": counts, "frame_sha256": frame_sha}


README = """# CMP 728 robot tours as ROS 2 recordings (version {version})

Six recordings, one per floor and tour: `kat1_tour0` to `kat2_tour2`. Each folder is a ROS 2 bag (rosbag2 version 9)
with one MCAP file, `<name>/<name>.mcap` (for example `kat1_tour0/kat1_tour0.mcap`), and `metadata.yaml`. Made by
`scripts/cmp728/ros2_export.py --version {version}` and checked by `scripts/cmp728/ros2_verify.py`. `export.json` lists
the inputs with their sha256 (the tour file, the crop manifest, the predictions, the geometry and camera files, and
each trajectory) and the message count of every topic.

The robot is simulated: it drives through the BIM plan of the floor (A* and pure pursuit) and, at each column, takes
the real frame of the recorded walk nearest to the pose it reached. The answers come from the classifier `{model}`
(the default is the 2.5D appearance head, seed 0) on the column crops of the {variant} variant. No label is in the
recordings.

The images are real site frames. Keep the files on your own computer; do not upload them before people in the frames
are blurred.

## Topics

| Topic | Type | What |
|---|---|---|
| `/tf`, `/tf_static` | tf2_msgs/TFMessage | `map`->`base_link` at 20 Hz; static `base_link`->`camera_link`->`camera_optical`; `map`->`view_<column>`->`view_<column>_optical` added at each capture |
| `/odom` | nav_msgs/Odometry | the exact pose in `map` and the speed over the step that ended at that time, at 20 Hz |
| `/cmd_vel` | geometry_msgs/Twist | the command that starts at that time (zero at the end), at 20 Hz |
| `/robot/path` | nav_msgs/Path | the path driven so far, one pose per second, every 5 s |
| `/robot/goal` | geometry_msgs/PoseStamped | the next capture goal |
| `/camera/image/compressed` | sensor_msgs/CompressedImage | the real frame taken at the column (JPEG) |
| `/camera/camera_info` | sensor_msgs/CameraInfo | the floor's camera model |
| `/inspection/crop/compressed` | sensor_msgs/CompressedImage | the column crop the classifier read |
| `/inspection/probabilities` | std_msgs/Float32MultiArray | p(starter bars), p(formwork), p(concrete) |
| `/inspection/result` | std_msgs/String | JSON with the column, the answer, the probabilities and timing |
| `/bim/markers` | visualization_msgs/MarkerArray | the floor (51 targets, core walls, slab outline, openings) and the robot body, every 5 s |
| `/inspection/markers` | visualization_msgs/MarkerArray | the answers so far (a coloured box and a label per column), at each capture and every 5 s |

Frames: `map` is the site plan frame (metres, z up). `base_link` is the robot (x forward); its pose is the simulator's
exact pose, so there is no `odom` frame. `camera_link` sits 1.43 m above it (a nominal height). `view_<column>` is the
plan position and heading of the real frame taken at that column, at the same nominal height and with no pitch or
roll, so a 3D overlay on the image is approximate. The optical frames look along z with x right and y down. Columns,
shear walls and core walls are drawn 3.0 m high, a nominal display height. Answer colours: starter bars orange,
formwork yellow, concrete blue; targets not yet inspected are faint grey boxes. The other markers: the slab outline
is a light grey line, the openings are magenta lines, the core walls grey boxes and the robot a dark blue cylinder
with a white arrow. The recording clock starts at 2026-12-01 00:00 UTC. `export.json` also holds the sha256 of each
real frame put into the recordings.

## Foxglove (no ROS needed)

1. Open Foxglove (desktop app or app.foxglove.dev), choose Open local file and pick `kat1_tour0/kat1_tour0.mcap`.
2. Add a 3D panel: display frame `map`; turn on `/bim/markers`, `/inspection/markers`, `/robot/path` and the TF frames.
3. Add an Image panel for `/camera/image/compressed` and a second one for `/inspection/crop/compressed`.
4. Add a Raw Messages panel for `/inspection/result`.
5. Add a Plot panel for `/odom.twist.twist.linear.x` and `/inspection/probabilities.data[0]`, `[1]`, `[2]`.
6. Press play.

## RViz2 and PlotJuggler (ROS 2 Jazzy, for example on Ubuntu in WSL2)

    sudo apt install ros-jazzy-image-transport-plugins ros-jazzy-plotjuggler-ros
    ros2 bag play kat1_tour0 --clock --start-paused
    rviz2 --ros-args -p use_sim_time:=true

In RViz2 set the fixed frame to `map` and add TF, MarkerArray (`/bim/markers` and `/inspection/markers`, each with
Durability Policy set to Transient Local), Path (`/robot/path`) and Image (`/camera/image/compressed`, transport
`compressed`). Then press space in the `ros2 bag play` terminal to start. PlotJuggler can stream the playing bag
(ROS 2 Topic Subscriber) or load the `.mcap` file directly.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    ap.add_argument("--preds", default=DEFAULT_PREDS)
    a = ap.parse_args()
    out = os.path.join(OUT_BASE, f"v{a.version}")
    if os.path.exists(out):
        sys.exit(f"{out} exists; give a new --version")
    preds_path = os.path.abspath(a.preds if os.path.isabs(a.preds) else os.path.join(W, a.preds))
    tours, variant, crops, preds = load_inputs(preds_path)
    model_name = os.path.splitext(os.path.basename(preds_path))[0]
    os.makedirs(out)
    inputs = [TOURS, MANIFEST, preds_path] + geometry_inputs()
    rec = {"made": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "script_sha256": sha256(__file__),
           "rosbags_store": "ROS2_JAZZY", "clock_origin_utc": "2026-12-01T00:00:00Z",
           "inputs_sha256": {rel(p): sha256(abs_path(p)) for p in inputs}, "preds": rel(preds_path),
           "model": model_name, "crop_variant": variant, "recordings": {}}
    for floor in tours["run_scope"]["floors"]:
        cam = croprule.load_camera(site_geom.FLOORS[floor]["code"])
        for k in tours["run_scope"]["tours"]:
            name = f"{floor.lower().replace('_', '')}_tour{k}"
            tour = tours["floors"][floor]["tours"][f"tour{k}"]
            info = write_tour(os.path.join(out, name), floor, int(k), tour, variant, crops, preds, cam, model_name)
            info["trajectory_sha256"] = sha256(abs_path(tour["trajectory"]["path"]))
            rec["recordings"][name] = info
            print(name, info["captures"], "captures,", sum(info["messages"].values()), "messages")
    with open(os.path.join(out, "export.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8") as f:
        f.write(README.format(version=a.version, model=model_name, variant=variant))
    print(out)


if __name__ == "__main__":
    main()
