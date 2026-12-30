"""Tests of dr_isaac_lidar.py (plan docs/superpowers/plans/2026-12-21-drone-isaac-test.md, Task 6: LiDAR check of the
flown paths).

The tour tests read the base scene package and gercekci-v2 (through dr_isaac, frame_ref only) and check the draw's
stages on the real stage roots (existence only). Every file goes under pytest's tmp_path: paths.OUT_DIR (the M4
trajectories folder), the module's OUT and, for the CLI, paths.ISX_OUT are patched. The run folders are hand-made
stand-ins of replay.py's flat-hold run with sensor_out.py's outputs; nothing runs Isaac Sim or uses the GPU.
"""
import dataclasses
import functools
import hashlib
import io
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_isaac as I  # noqa: E402
import dr_isaac_lidar as L  # noqa: E402
import dr_world as W  # noqa: E402

import m4_paths  # noqa: E402  (scripts/isaac, on sys.path through dr_isaac)
import replay  # noqa: E402
import traj_read  # noqa: E402

DRAW, STOREY = "c029_d03", 4          # a formwork_deck storey-draw with M3 carryover stages (Task 0)


@functools.lru_cache(maxsize=1)
def _storey():
    return I.load_storey(DRAW, STOREY)


@pytest.fixture
def out(monkeypatch, tmp_path):
    monkeypatch.setattr(L.paths, "OUT_DIR", str(tmp_path / "isaac_out"))
    monkeypatch.setattr(L, "OUT", str(tmp_path / "lidar_check"))
    return tmp_path


def _path(n: int) -> list:
    """n poses 0.25 m apart going east from the storey's start, with a small zigzag in y."""
    x0, y0 = (float(v) for v in _storey().storey.start)
    return [[x0 + 0.25 * k, y0 + 0.1 * (k % 3)] for k in range(n)]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)


def _ring(x: float, y: float, z: float, r: float, n: int = 72) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([x + r * np.cos(a), y + r * np.sin(a), np.full(n, z)])


def _fake_run(root: str, stem: str, points: dict, shift: float = 0.0, out_json: bool = True, out_sha=None,
              **change) -> str:
    """A stand-in of replay.py's flat-hold run of the tour stem with sensor_out.py's outputs: frames.npz holds the
    tour's held LiDAR poses (6 render frames a sweep; shift moves the frames of sweep 1 east),
    out/lidar/drone_3d/<i>.npz the scene points given for sweep i plus one miss, run.json names the tour's present
    files (change overrides its fields) and out/out.json, written last, names run.json's sha256 (out_sha overrides
    it)."""
    content = traj_read.read(stem)
    sweeps = traj_read.sweep_poses(content, "drone_3d")
    per = 6
    pose = np.array([sw["poses"][0, 1:8] for sw in sweeps for _ in range(per)], np.float64)
    pose[per:2 * per, 0] += shift
    t_pose = np.array([sw["t0"] for sw in sweeps for _ in range(per)], np.float64)
    _write(os.path.join(root, "frames.npz"), _npz(drone_3d_pose=pose, drone_3d_t_pose=t_pose))
    folder = m4_paths.m4_folder("trajectories")
    files = {}
    for ext in (".json", ".npz"):
        with open(os.path.join(folder, stem + ext), "rb") as f:
            files[ext] = _sha(f.read())
    rec = {"tour": stem, "variant": "carryover", "pass": "flat", "mode": "hold", "draw": content["meta"]["draw"],
           "placement": "held_pose", "step_hz": 60, "sweeps": {"drone_3d": len(sweeps)}, "trajectory": files}
    rec.update(change)
    data = json.dumps(rec, indent=1).encode("utf-8")
    _write(os.path.join(root, "run.json"), data)
    for i in range(len(sweeps)):
        p = np.asarray(points.get(i, np.zeros((0, 3))), np.float64).reshape(-1, 3)
        _write(os.path.join(root, "out", "lidar", "drone_3d", f"{i}.npz"),
               _npz(points_scene=np.vstack([p, [[np.nan] * 3]]), hit=np.r_[np.ones(len(p), bool), False]))
    if out_json:
        _write(os.path.join(root, "out", "out.json"),
               json.dumps({"run_json_sha256": out_sha or _sha(data)}).encode("utf-8"))
    return root


# ------------------------------------------------------------------------------------------------ the tour
def test_path_tour_holds_every_10th_pose(out):
    s, path = _storey(), _path(25)
    got = L.write_path_tour("lidar_t1", path, DRAW, STOREY)
    folder = m4_paths.m4_folder("trajectories")
    assert got == os.path.join(folder, "lidar_t1.json") and os.path.isfile(got)
    assert sorted(os.listdir(folder)) == ["lidar_t1.json", "lidar_t1.npz"]
    content = traj_read.read("lidar_t1")
    meta = content["meta"]
    assert (meta["vehicle"], meta["kind"], meta["draw"], meta["dataset"]) == ("drone", "browser", DRAW, I.DATASET)
    assert set(meta["lidars"]) == {"drone_3d"} and meta["lidars"]["drone_3d"]["rate_hz"] == 10.0
    pc = meta["path_check"]
    assert pc["path_index"] == [0, 10, 20] and pc["every"] == 10 and pc["path_poses"] == 25
    assert pc["storey"] == STOREY and pc["floor_top"] == pytest.approx(s.floor_top)
    z = s.floor_top + 1.5
    assert pc["flight_z"] == pytest.approx(z) and pc["sensor"] == "drone_3d"
    plan = replay.plan_run(content, "flat", "hold")              # replay.py --pass flat --mode hold takes the tour
    held = replay.frame_poses(plan, content)["drone_3d"]["pose"]
    per = plan["step_hz"] // 10
    cams = traj_read.camera_samples(content)
    for j, k in enumerate(pc["path_index"]):
        sw = pc["sweeps"][j]
        rows = held[sw * per:(sw + 1) * per]
        assert len(rows) == per
        assert np.allclose(rows[:, :3], [path[k][0], path[k][1], z - 0.12], atol=1e-6)   # the LiDAR 0.12 m below
        assert pc["samples"][j] == pytest.approx(path[k])
        at = [c["pose"] for c in cams if abs(c["t"] - sw / 10.0) < 1e-9]
        assert at and all(np.allclose([p["x"], p["y"], p["z"]], [path[k][0], path[k][1], z], atol=1e-6) for p in at)
    assert len(traj_read.sweep_poses(content, "drone_3d")) > max(pc["sweeps"])
    with open(got, "rb") as f:
        before = f.read()
    assert b"\r" not in before
    with pytest.raises(FileExistsError):
        L.write_path_tour("lidar_t1", path, DRAW, STOREY)
    with open(got, "rb") as f:
        assert f.read() == before


def test_path_tour_camera_samples_are_the_held_samples(out):
    """replay.py refuses a camera sample whose depth equals the previous one byte for byte when the two poses differ
    (render_frames.is_stale): every camera sample is an arrival's own pose (no sample evaluated in the tail's hover),
    and a path that comes back to a pose within float error gives the very same pose."""
    path = _path(21)
    path[10] = [path[0][0] + 1e-13, path[0][1] - 1e-13]          # back at the start after 10 moves
    L.write_path_tour("lidar_t6", path, DRAW, STOREY)
    content = traj_read.read("lidar_t6")
    goals = content["meta"]["goals"]
    cams = traj_read.camera_samples(content)
    assert [c["pose"] for c in cams] == [g["pose"] for g in goals]           # the samples and the tail's end only
    assert [c["t"] for c in cams] == [g["arrival_t"] for g in goals]
    assert cams[0]["pose"] == cams[1]["pose"] and cams[-1]["pose"] == cams[-2]["pose"]
    pc = content["meta"]["path_check"]
    assert pc["samples"][0] == pc["samples"][1] and len(pc["samples"]) == 3


def test_path_tour_keeps_the_last_sample_sweep_on_a_long_path(out):
    """The legs' summed duration drifts below the sweep grid (100 samples sum to 9.99999999999998 s plus the tail);
    the tail's hover keeps the last sample's sweep stored, which replay.py's plan then holds."""
    x0, y0 = (float(v) for v in _storey().storey.start)
    path = [[x0 + 0.01 * k, y0] for k in range(991)]                 # 100 samples
    L.write_path_tour("lidar_long", path, DRAW, STOREY)
    content = traj_read.read("lidar_long")
    pc = content["meta"]["path_check"]
    assert len(pc["path_index"]) == 100 and pc["sweeps"] == list(range(100))
    plan = replay.plan_run(content, "flat", "hold")
    assert len(plan["sweeps"]["drone_3d"]) > 99
    held = replay.frame_poses(plan, content)["drone_3d"]["pose"]
    assert np.allclose(held[99 * 6:100 * 6, :2], pc["samples"][99], atol=1e-6)


def test_path_tour_sampling_and_refusals(out):
    path = _path(7)
    L.write_path_tour("lidar_t5", path, DRAW, STOREY, every=3)
    assert traj_read.read("lidar_t5")["meta"]["path_check"]["path_index"] == [0, 3, 6]
    L.write_path_tour("lidar_one", path[:1], DRAW, STOREY)
    one = traj_read.read("lidar_one")["meta"]["path_check"]
    assert one["path_index"] == [0] and one["sweeps"] == [0]
    for bad in ([], [[1.0]], [[1.0, float("nan")]], [[[1.0, 2.0]]]):
        with pytest.raises(ValueError):
            L.write_path_tour("lidar_bad", bad, DRAW, STOREY)
    for every in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            L.write_path_tour("lidar_bad", path, DRAW, STOREY, every=every)
    with pytest.raises(ValueError):
        L.write_path_tour("../x", path, DRAW, STOREY)
    with pytest.raises(ValueError, match="c074_d08"):            # M5 stages but no M3 carryover stages (Task 1)
        L.write_path_tour("lidar_bad", path, "c074_d08", 2)
    assert not os.path.exists(os.path.join(m4_paths.m4_folder("trajectories"), "lidar_bad.json"))


# ------------------------------------------------------------------------------------------------ the check
def test_check_clearance_from_points(out):
    s, path = _storey(), _path(25)
    L.write_path_tour("lidar_t2", path, DRAW, STOREY)
    pc = traj_read.read("lidar_t2")["meta"]["path_check"]
    z = s.floor_top + 1.5
    pts = {}
    for j, k in enumerate(pc["path_index"]):
        x, y = path[k]
        p = [_ring(x, y, z, 3.0), _ring(x, y, s.floor_top, 0.1),        # the floor below, outside the band
             _ring(x, y, z + 0.31, 0.15), _ring(x, y, z - 0.31, 0.15)]   # just outside the +-0.3 m band
        if j == 1:                                                        # a wall 0.2 m east of the second sample
            p.append(np.column_stack([np.full(11, x + 0.2), y + np.linspace(-0.5, 0.5, 11), np.full(11, z + 0.25)]))
        pts[pc["sweeps"][j]] = np.vstack(p)
    run = _fake_run(str(out / "runs" / "flat-hold"), "lidar_t2", pts)
    r = L.check(run, s)
    assert r["poses_below_0_25"] == 1
    assert r["min_clearance_m"] == pytest.approx(0.2, abs=1e-9)
    assert [p["path_index"] for p in r["poses"]] == [0, 10, 20]
    assert [p["clearance_m"] for p in r["poses"]] == pytest.approx([3.0, 0.2, 3.0], abs=1e-9)
    assert [p["band_returns"] for p in r["poses"]] == [72, 83, 72]
    assert (r["samples"], r["clearance_line_m"], r["band_m"], r["sensor"]) == (3, 0.25, 0.3, "drone_3d")
    assert (r["key"], r["tour"], r["run"]) == (s.key, "lidar_t2", "carryover/lidar_t2/flat-hold")
    assert {"rtx_cells", "grid_cells", "rtx_in_grid", "grid_in_rtx", "within_0_2_m"} <= set(r["agreement"])
    assert r["agreement"]["rtx_cells"] > 0
    json.dumps(r, allow_nan=False)


def test_check_refuses_a_run_that_is_not_the_tours_held_sweeps(out):
    s, path = _storey(), _path(15)
    L.write_path_tour("lidar_t3", path, DRAW, STOREY)
    base = out / "runs3"
    ok = _fake_run(str(base / "ok"), "lidar_t3", {})
    r = L.check(ok, s)
    assert r["min_clearance_m"] is None and r["poses_below_0_25"] == 0          # no return in the band at all
    assert [p["clearance_m"] for p in r["poses"]] == [None, None]
    cases = {"moving": {"mode": "moving"}, "colour": {"pass": "colour"}, "full": {"variant": "full"},
             "frame_pose": {"placement": "frame_pose"}, "other_tour": {"tour": "lidar_t1"},
             "tour_files": {"trajectory": {".json": "0", ".npz": "0"}}, "few_sweeps": {"sweeps": {"drone_3d": 1}},
             "shifted": {"shift": 0.05}, "stale_out": {"out_sha": "0" * 64}, "no_out": {"out_json": False}}
    for name, change in cases.items():
        run = _fake_run(str(base / name), "lidar_t3", {}, **change)
        with pytest.raises(ValueError):
            L.check(run, s)
    with pytest.raises(ValueError, match="out.json"):
        L.check(str(base / "no_out"), s)
    with pytest.raises(ValueError):
        L.check(ok, dataclasses.replace(s, storey_index=3))
    with pytest.raises(ValueError):
        L.check(ok, dataclasses.replace(s, draw="c052_d02"))


def test_agreement_shares_on_a_toy_grid():
    outline = np.array([[0.03, 0.03], [9.97, 0.03], [9.97, 9.97], [0.03, 9.97]], float)   # off the cell edges
    wall = np.array([[5.02, 4.52], [5.18, 4.52], [5.18, 5.48], [5.02, 5.48]], float)   # cells x 5.0-5.2, y 4.5-5.5
    g = W.grid_of([wall], outline)
    assert int(g.occ[50:60, 55:57].sum()) == 20 and int(g.occ[6:104, 6:104].sum()) == 20
    face = np.column_stack([np.full(10, 5.03), 4.55 + 0.1 * np.arange(10)])       # the wall's west face, 10 cells
    free = np.array([[3.05, 5.05], [3.05, 4.05], [4.55, 6.55], [4.95, 5.05]])       # the last one next to the face
    far = np.array([[50.0, 50.0]])                                                  # off the grid: not counted
    a = L.agreement(g, [[4.0, 5.0]], np.vstack([face, face + [0.0, 0.01], free, far]), max_range=2.0)
    assert (a["rtx_cells"], a["grid_cells"]) == (14, 20)
    assert a["rtx_in_grid"] == pytest.approx(10 / 14) and a["grid_in_rtx"] == pytest.approx(10 / 20)
    assert a["within_0_2_m"]["rtx_in_grid"] == pytest.approx(11 / 14)
    assert a["within_0_2_m"]["grid_in_rtx"] == pytest.approx(1.0)
    e = L.agreement(g, [[4.0, 5.0]], np.zeros((0, 2)), max_range=2.0)
    assert e["rtx_cells"] == 0 and e["rtx_in_grid"] is None and e["grid_in_rtx"] == 0.0
    assert e["within_0_2_m"] == {"rtx_in_grid": None, "grid_in_rtx": 0.0}
    o = L.agreement(g, [[1.0, 5.0]], np.zeros((0, 2)), max_range=1.5)
    assert o["grid_cells"] == 24                 # outside the outline counts only as its edge next to free cells


# ------------------------------------------------------------------------------------------------ the CLI
def test_cli_tour_and_check_write_once(out, monkeypatch):
    s, path = _storey(), _path(15)
    ep = {"policy": "greedy", "key": s.key, "draw": DRAW, "storey": STOREY, "path": path, "views": [],
          "deterministic": True, "sample_seed": None}
    ep_path = out / "nav" / "runA" / f"greedy_{DRAW}_s{STOREY}.json"
    data = json.dumps(ep).encode("utf-8")
    _write(str(ep_path), data)
    assert L.main(["tour", "--episode", str(ep_path)]) == 0
    stem = f"lidar_runA_greedy_{DRAW}_s{STOREY}"
    pc = traj_read.read(stem)["meta"]["path_check"]
    assert pc["path_index"] == [0, 10]
    assert pc["source"]["policy"] == "greedy" and pc["source"]["episode_sha256"] == _sha(data)
    assert pc["source"]["key"] == s.key and pc["source"]["episode"].endswith(f"greedy_{DRAW}_s{STOREY}.json")
    monkeypatch.setattr(L.paths, "ISX_OUT", str(out / "isx").replace("\\", "/"))
    run = m4_paths.m4_folder("tour_runs", "carryover", stem, "flat-hold")
    _fake_run(run, stem, {})
    assert L.main(["check", "--run", f"carryover/{stem}/flat-hold"]) == 0
    res = os.path.join(L.OUT, stem + ".json")
    with open(res, "rb") as f:
        written = f.read()
    assert b"\r" not in written and json.loads(written) == json.loads(json.dumps(L.check(run, s)))
    with pytest.raises(FileExistsError):
        L.main(["check", "--run", f"carryover/{stem}/flat-hold"])
    with open(res, "rb") as f:
        assert f.read() == written


def test_cli_tour_reads_the_nested_episode_file(out):
    """Task 3's episode file (dr_isaac._nav_episode) keeps the identity at the top level and run_episode's dict, with
    the path, under "result"; a result of another storey-draw than its identity is refused and writes nothing."""
    s, path = _storey(), _path(15)
    res = {"path": path, "views": [], "key": s.key, "draw": DRAW, "storey": STOREY, "level": "isaac",
           "deterministic": True, "sample_seed": None}
    doc = {"format": "drone-isaac-episode/1", "dataset": I.DATASET, "policy": "greedy", "seed": 0, "key": s.key,
           "draw": DRAW, "storey": STOREY, "storey_seed": 0, "level": "isaac", "deterministic": True,
           "sample_seed": None, "model": None, "seconds": 1.0, "code_sha16": {}, "reachable": [], "piers": [],
           "result": res}
    ep_path = out / "nav" / "runB" / f"greedy_{DRAW}_s{STOREY}.json"
    data = json.dumps(doc).encode("utf-8")
    _write(str(ep_path), data)
    assert L.main(["tour", "--episode", str(ep_path)]) == 0
    pc = traj_read.read(f"lidar_runB_greedy_{DRAW}_s{STOREY}")["meta"]["path_check"]
    assert pc["path_index"] == [0, 10]
    assert pc["source"]["policy"] == "greedy" and pc["source"]["episode_sha256"] == _sha(data)
    assert pc["source"]["key"] == s.key and pc["source"]["deterministic"] is True
    folder = m4_paths.m4_folder("trajectories")
    for field, value in (("draw", "c074_d08"), ("storey", STOREY + 1), ("key", "c029_d03_s9")):
        bad = dict(doc, result=dict(res, **{field: value}))
        bad_path = out / "nav" / "runC" / f"bad_{field}.json"
        _write(str(bad_path), json.dumps(bad).encode("utf-8"))
        with pytest.raises(ValueError, match=f"result {field} "):
            L.main(["tour", "--episode", str(bad_path)])
        assert not os.path.exists(os.path.join(folder, f"lidar_runC_bad_{field}.json"))
