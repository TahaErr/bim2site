"""M4 Task 17: the tour builder (tour_build.py): the robot's grid from the collision world, the check draw and the
drone's goals from a confirmed dataset, the content of a tour with its IMU, odometry and read-out records, the files
and the command line."""
import copy
import json
import math
import os

import numpy as np
import pytest

import jsnum
import paths as P
import profiles
import tour_build as TB
import trajectory as T
from conftest import import_closure, loaded_on_import, make_dataset, meta, write_site_package
from test_trajectory import drone_content, robot_content

SITE_DRAW = {"seeds": {"geometry": 1, "plywood": 1, "clutter": 2}, "sun_elevation": 45.0, "sun_azimuth": 120.0,
             "clutter_density": 0.6, "requested": ["concrete", "concrete"], "mixed": [None, None]}
STATES = ["concrete"] * 6


class BandWorld:
    """A stand-in world: one storey on a 20 x 10 m slab with a hole, a box from 0 to 1 m and one from 1.7 to 2.5 m."""
    storeys = [{"floor_top": 0.0}]

    def floor_top(self, k):
        return 0.0

    def floor_slabs(self, k):
        return [([(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)], [[(15.0, 4.0), (17.0, 4.0), (17.0, 6.0),
                                                                          (15.0, 6.0)]])]

    def summary(self):
        return {"boxes": [[1, "column", 0, 5.0, 5.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0],
                          [2, "beam", 0, 10.0, 5.0, 1.0, 0.0, 0.5, 0.5, 1.7, 2.5]]}

    def band_slabs(self, lo, hi):
        return []


def test_robot_grid_band():
    grid = TB.robot_grid(BandWorld(), 0, 0.30)
    assert not grid.is_plannable(np.array([5.0, 5.0]))           # the low box
    assert grid.is_plannable(np.array([10.0, 5.0]))              # the box above 1.6 m never enters
    assert not grid.is_plannable(np.array([16.0, 5.0]))          # the slab's hole
    assert grid.is_plannable(np.array([2.0, 8.0])) and not grid.is_plannable(np.array([25.0, 5.0]))


def raised_slab_world():
    """A real collision world of two storeys: the site's slab (storey 0, top 0 m, 20 x 10 m) and a slab of storey 1 that
    stands 0.45 to 0.6 m high over x 8 to 14 m and y 2 to 8 m, as the base scene's raised ground-floor slab stands in
    the site's band."""
    import collision as C
    import states
    site = C.ExtraElement(id=0, storey=0, z0=-0.2, z1=0.0, obb=None, role="slab",
                          footprint=((0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)), holes=())
    raised = C.ExtraElement(id=1, storey=1, z0=0.45, z1=0.6, obb=None, role="slab",
                            footprint=((8.0, 2.0), (14.0, 2.0), (14.0, 8.0), (8.0, 8.0)), holes=())
    scene = {"storeys": [{"floor_top": 0.0}, {"floor_top": 0.6}], "elements": [site, raised],
             "bounds": {"min": [0.0, 0.0, -0.2], "max": [20.0, 10.0, 3.0]}}
    return C.CollisionWorld(scene, states.effective_for_draw((), 2, ["concrete"] * 2, [None] * 2, 7), 7)


def test_robot_grid_blocks_slabs_of_other_storeys_in_the_band():
    """A slab of another storey that meets the band blocks the robot's grid as it blocks vehicles.js groundStatus, and
    a path goes round it (the final review of M4: the raised ground-floor slab over the site's storey)."""
    world = raised_slab_world()
    assert [s.floor_of for s in world.slabs] == [0, 1]
    grid = TB.robot_grid(world, 0, 0.30)
    for x, y in ((11.0, 5.0), (8.1, 5.0), (13.9, 2.1)):
        assert not world.ground_status(x, y, 0, 0.30)[1] and not grid.is_plannable(np.array([x, y]))
    for x, y in ((4.0, 5.0), (17.0, 5.0), (11.0, 9.0)):
        assert world.ground_status(x, y, 0, 0.30)[1] and grid.is_plannable(np.array([x, y]))
    polyline, length = grid.plan_path(np.array([4.0, 5.0]), np.array([17.0, 5.0]))
    path = np.asarray(polyline, float)
    assert len(path) > 2 and length > 13.0                       # round the slab, not straight through it
    for a, b in zip(path[:-1], path[1:]):
        for u in np.linspace(0.0, 1.0, max(2, int(np.linalg.norm(b - a) / 0.05) + 1)):
            x, y = a + u * (b - a)
            assert world.ground_status(float(x), float(y), 0, 0.30)[1], (x, y)
    assert world.band_slabs(0.05, 1.6) == [(world.slabs[1].rings[0], [])]
    assert world.band_slabs(0.61, 1.6) == []


def drone_meta(frame, pose, mode="drone", combo=0, draw=0):
    m = meta(STATES, mode=mode, combo=combo, frame=frame, draw=draw)
    m["camera"]["pose"] = dict(m["camera"]["pose"], **pose)
    return m


def synthetic_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "DATASETS_DIR", str(tmp_path / "datasets"))
    poses = [{"x": 1.0, "y": 2.0, "z": 9.0, "yaw_deg": 10.0, "pitch_deg": 30.0, "h": None},
             {"x": 4.0, "y": 6.0, "z": 11.0, "yaw_deg": -40.0, "pitch_deg": 50.0, "h": None},
             {"x": 7.0, "y": 1.0, "z": 8.0, "yaw_deg": 90.0, "pitch_deg": 20.0, "h": None}]
    frames = {"c000/f0000": meta(STATES, mode="target", frame=0, draw=0),
              "c000/f0001": drone_meta(1, poses[0]), "c000/f0002": meta(STATES, mode="walk", frame=2, draw=0),
              "c000/f0003": drone_meta(3, poses[1]),
              "c000/f0012": drone_meta(12, poses[2], draw=1),                # another draw
              "c001/f0001": drone_meta(1, poses[2], combo=1, draw=0)}       # another combination
    make_dataset(tmp_path / "datasets" / "synth", {"scene": P.SCENE_ID}, frames)
    return poses


def test_drone_goals_from_dataset(tmp_path, monkeypatch):
    poses = synthetic_frames(tmp_path, monkeypatch)
    got = TB.drone_goals("synth", "c000_d00")
    assert [{k: g[k] for k in poses[0]} for g in got] == poses[:2]
    assert TB.drone_goals("synth", "c000_d01") and TB.drone_goals("synth", "c005_d00") == []


def test_check_draw_rule(tmp_path, monkeypatch):
    synthetic_frames(tmp_path, monkeypatch)
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    records = [{"key": "c000_f0012", "draw": "c000_d01", "mode": "drone"},     # one drone frame
               {"key": "c001_f0001", "draw": "c001_d00", "mode": "drone"},     # one drone frame
               {"key": "c000_f0000", "draw": "c000_d00", "mode": "target"}]    # two drone frames
    path = P.frames_json("synth")
    os.makedirs(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"dataset": "synth", "scene": P.SCENE_ID, "frames": records}, f)
    with pytest.raises(ValueError, match="no draw"):
        TB.check_draw("synth")                                                 # no stages yet
    os.makedirs(os.path.join(P.run_folder("stages", "synth", "carryover"), "c000_d00"))
    with pytest.raises(ValueError, match="no draw"):
        TB.check_draw("synth")                                                 # stages in one variant only
    os.makedirs(os.path.join(P.run_folder("stages", "synth", "full"), "c000_d00"))
    assert TB.check_draw("synth") == "c000_d00"


def test_seed_roots():
    for vehicle, content in (("robot", robot_content("browser")), ("robot", robot_content("device")),
                             ("drone", drone_content(prof=profiles.profile("drone", "browser"))),
                             ("drone", drone_content())):
        kind = content["meta"]["kind"]
        prof = profiles.profile(vehicle, kind)
        recs = TB.records(content, prof, 20261210)
        assert set(recs) == {"imu", "odometry", "readouts"}
        imu, odo = recs["imu"]["meta"], recs["odometry"]["meta"]
        if kind == "browser":
            assert imu == {"seed_root": "imu_browser", "seed": jsnum.seed_for(20261210, "imu_browser")}
        else:
            assert imu == {"seed_root": "imu_device", "seed": [jsnum.seed_for(20261210, "imu_device")]}
        if vehicle == "drone":
            assert odo == {}
        elif kind == "browser":
            assert (odo["seed_root"], odo["seed"]) == ("odometry_browser",
                                                       jsnum.seed_for(20261210, "odometry_browser"))
        else:
            assert odo["seed"] == [jsnum.seed_for(20261210, "odometry_device")]
            assert odo["platform_seed_root"] == "odometry_platform"
            assert odo["platform_seed"] == [jsnum.seed_for(prof["odometry"]["platform_seed"], "odometry_platform")]
        assert recs["readouts"]["meta"] == {}


def test_sampling_options():
    base = ["--vehicle", "robot", "--profile", "device", "--dataset", "gercekci-v2", "--tour", "t"]
    assert TB.parse(base + ["--camera-hz", "5", "--lidar-window-s", "12.5"]).sampling == {"camera_hz": 5.0,
                                                                                           "lidar_window_s": 12.5}
    assert TB.parse(base + ["--camera-hz", "5"]).sampling == {"camera_hz": 5.0, "lidar_window_s": 30.0}
    assert TB.parse(base + ["--lidar-window-s", "all"]).sampling == {"camera_hz": 1.0, "lidar_window_s": None}
    assert TB.parse(base).sampling is None
    assert TB.parse(base).seed == 20261210


def small(tmp_path, monkeypatch):
    pkg = write_site_package(tmp_path / "pkg")
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    return pkg


def test_build_robot_small(tmp_path, monkeypatch):
    pkg = small(tmp_path, monkeypatch)
    order = []
    write_new = P.write_new
    monkeypatch.setattr(P, "write_new", lambda path, data: order.append(os.path.basename(path)) or write_new(path,
                                                                                                          data))
    stems = TB.build("robot", "device", "synth", "c000_d00", 0, "small", 7, None, package=pkg, scene_draw=SITE_DRAW)
    assert stems == ["small", "small_imu", "small_odometry", "small_readouts"]
    assert order == ["small.npz", "small.json", "small_imu.npz", "small_imu.json", "small_odometry.npz",
                     "small_odometry.json", "small_readouts.npz", "small_readouts.json"]
    folder = os.path.join(P.OUT_DIR, "m4", "trajectories")
    for stem in stems[1:]:
        with open(os.path.join(folder, stem + ".json"), "rb") as f:
            js = json.loads(f.read().decode("utf-8"))
        with open(os.path.join(folder, stem + ".npz"), "rb") as f:
            assert js["npz_sha256"] == P.sha256(f.read()) and set(js["code"]) == set(TB.CODE_FILES)
    with pytest.raises(FileExistsError):
        TB.build("robot", "device", "synth", "c000_d00", 0, "small", 7, None, package=pkg, scene_draw=SITE_DRAW)


def test_content_equals_build(tmp_path, monkeypatch):
    pkg = small(tmp_path, monkeypatch)
    c = TB.content("robot", "browser", "synth", "c000_d00", 0, "eq", 3, None, package=pkg, scene_draw=SITE_DRAW)
    TB.build("robot", "browser", "synth", "c000_d00", 0, "eq", 3, None, package=pkg, scene_draw=SITE_DRAW)
    folder = os.path.join(P.OUT_DIR, "m4", "trajectories")

    def read(name):
        with open(os.path.join(folder, name), "rb") as f:
            return f.read()

    assert (read("eq.npz"), read("eq.json")) == T.content_bytes(c["trajectory"])
    for name in ("imu", "odometry", "readouts"):
        assert (read(f"eq_{name}.npz"), read(f"eq_{name}.json")) == TB.record_bytes(c[name])
    assert copy.deepcopy(c["trajectory"]["meta"]["goals"]) and c["trajectory"]["meta"]["storey"] == 0


def test_largest_on_the_ms_grid():
    """The largest speed, acceleration and tilt come from the 1 ms grid, which holds every stored 200 Hz sample."""
    for traj in (robot_content("device"), drone_content()):
        arrays = traj["arrays"]
        big = TB.largest(traj)
        speed = np.linalg.norm(arrays["v"], axis=1).max()
        acc = np.linalg.norm(arrays["a"], axis=1).max()
        tilt = max(math.degrees(math.acos(min(1.0, T._matrix(q)[2, 2]))) for q in arrays["q"])
        for key, low in (("speed", speed), ("acceleration", acc), ("tilt_deg", tilt)):
            assert low - 1e-12 <= big[key] <= low * 1.05 + 1e-9, key


def test_tour_build_imports_no_engine():
    assert loaded_on_import("tour_build", ["pxr", "omni", "isaacsim", "carb"]) == []
    assert set(TB.CODE_FILES) == import_closure("tour_build.py")
