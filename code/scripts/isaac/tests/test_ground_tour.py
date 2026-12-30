"""M4 Task 5: the robot's tours (ground_tour.py): robot.py's tracker with a profile's limits and plant, the device
profile's ramped step, the pose at any time and the wheel speeds.

With the browser profile run_ground_tour equals robot.run_tour (frozen, through frozen.load) array for array and bit
for bit; with the device profile the commands ramp within each 0.05 s step, so that the acceleration stays within the
limits everywhere, and pose_at evaluates either plant exactly with one rule for step boundaries.
"""
import math
import struct
from types import SimpleNamespace

import numpy as np

import frozen
import ground_tour as GT
import profiles


def room_grid(walls=(), boundary=((0.0, 0.0), (12.0, 0.0), (12.0, 8.0), (0.0, 8.0))):
    robot = frozen.load("robot")
    obstacles = [np.array(w, float) for w in walls]
    return robot.OccupancyGrid(obstacles, np.array(boundary, float), res=0.1)


def rect(x0, y0, x1, y1):
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def small_grid_cases():
    """Three synthetic grids with a start and goals, two seeds each: a room with two blocks, an L-shaped floor and a
    room with a goal inside a block (not plannable) and one behind a wall (another way round)."""
    cases = []
    g1 = room_grid([rect(4, 2, 5, 6), rect(8, 0, 9, 4)])
    goals1 = [{"id": "a", "x": 10.5, "y": 6.0, "psi": 1.0}, {"id": "b", "x": 2.0, "y": 6.5, "psi": -2.0},
              {"id": "c", "x": 6.5, "y": 1.5, "psi": 3.0}]
    g2 = room_grid(boundary=((0.0, 0.0), (10.0, 0.0), (10.0, 3.0), (3.0, 3.0), (3.0, 9.0), (0.0, 9.0)))
    goals2 = [{"id": "far", "x": 1.5, "y": 8.0, "psi": 0.5}, {"id": "end", "x": 9.0, "y": 1.5, "psi": -1.5}]
    g3 = room_grid([rect(5, 0, 5.4, 6.5), rect(1.5, 4, 2.5, 5)])
    goals3 = [{"id": "in", "x": 2.0, "y": 4.5, "psi": 0.0}, {"id": "behind", "x": 8.0, "y": 2.0, "psi": 2.5},
              {"id": "top", "x": 6.0, "y": 7.5, "psi": -0.7}]
    for grid, start, goals in ((g1, (1.0, 1.0, 0.0), goals1), (g2, (1.0, 1.0, 0.3), goals2),
                               (g3, (1.0, 1.0, -0.4), goals3)):
        for seed in (1, 2):
            cases.append((grid, start, goals, seed))
    return cases


def device_case():
    grid = room_grid([rect(4, 2, 5, 6), rect(8, 0, 9, 4)])
    goals = [{"id": "a", "x": 10.5, "y": 6.0, "psi": 1.0}, {"id": "b", "x": 2.0, "y": 6.5, "psi": -2.0},
             {"id": "c", "x": 6.5, "y": 1.5, "psi": 3.0}]
    return grid, (1.0, 1.0, 0.0), goals, 7


def bits(a) -> bytes:
    return np.asarray(a, np.float64).tobytes()


def same_result(ref, got, path="") -> bool:
    """ref and got are equal: dicts by key (got may add 'commands' at the top), arrays and floats bit for bit."""
    if isinstance(ref, dict):
        keys = set(got) - ({"commands"} if path == "" and "commands" not in ref else set())
        if set(ref) != keys:
            raise AssertionError(f"{path}: keys {sorted(set(ref) ^ keys)}")
        return all(same_result(ref[k], got[k], f"{path}.{k}") for k in ref)
    if isinstance(ref, np.ndarray):
        if not (isinstance(got, np.ndarray) and ref.shape == got.shape and bits(ref) == bits(got)):
            raise AssertionError(f"{path}: arrays differ")
        return True
    if isinstance(ref, (list, tuple)):
        if len(ref) != len(got):
            raise AssertionError(f"{path}: lengths {len(ref)} and {len(got)}")
        return all(same_result(a, b, f"{path}[{i}]") for i, (a, b) in enumerate(zip(ref, got)))
    if isinstance(ref, float) and isinstance(got, float):
        if struct.pack("<d", ref) != struct.pack("<d", got) and not (math.isnan(ref) and math.isnan(got)):
            raise AssertionError(f"{path}: {ref!r} != {got!r}")
        return True
    if ref != got:
        raise AssertionError(f"{path}: {ref!r} != {got!r}")
    return True


def sample(res, prof, hz):
    cmd = res["commands"]
    start = res["start"]
    starts = GT.step_starts(cmd, start, prof)
    n = int(round(len(cmd) * prof["dt"] * hz))
    rows = [GT.pose_at(cmd, start, k / hz, prof, starts) for k in range(n + 1)]
    return SimpleNamespace(**{key: np.array([r[key] for r in rows]) for key in rows[0]})


def test_browser_profile_equals_robot_py():
    robot = frozen.load("robot")
    prof = profiles.profile("robot", "browser")
    captured = 0
    for grid, start, goals, seed in small_grid_cases():
        ref, got = robot.run_tour(grid, start, goals, seed), GT.run_ground_tour(grid, start, goals, seed, prof)
        assert same_result(ref, got)
        assert np.array_equal(got["commands"], np.column_stack([ref["trajectory"]["v"][1:],
                                                                ref["trajectory"]["omega"][1:]]))
        captured += ref["totals"]["captured"]
    assert captured >= 8


def test_limits_hold_everywhere():
    for kind in ("browser", "device"):
        prof = profiles.profile("robot", kind)
        res = GT.run_ground_tour(*device_case(), prof)
        assert res["totals"]["captured"] == 3
        s = sample(res, prof, hz=1000)
        assert s.v.min() >= 0 and s.v.max() <= 0.5 + 1e-12 and np.abs(s.w).max() <= 1.0 + 1e-12
        assert np.abs(s.a).max() <= 0.5 + 1e-12 and np.abs(s.alpha).max() <= 2.0 + 1e-12
        if kind == "device":
            assert max(np.abs(w).max() for w in GT.wheel_speeds(s.v, s.w, prof)) <= GT.wheel_limit(prof)


def test_step_boundaries():
    dt = 0.05
    up = [(min(0.5, 0.025 * (i + 1)), 0.0) for i in range(20)]
    turn = [(0.5, min(1.0, 0.1 * (i + 1))) for i in range(10)]
    down = [(max(0.0, 0.5 - 0.025 * (i + 1)), max(0.0, 1.0 - 0.1 * (i + 1))) for i in range(20)]
    stop = [(0.0, 0.0)] * 1200                                         # 60 s
    cmd = np.array(up + turn + down + stop + up, float)
    start = (2.0, 3.0, 0.4)
    for kind in ("browser", "device"):
        prof = profiles.profile("robot", kind)
        starts = GT.step_starts(cmd, start, prof)
        for i in (0, 1, 17, 49, 50, 600, 1250, len(cmd)):
            exact = GT.pose_at(cmd, start, i * dt, prof, starts)
            for t in (i * dt - 5e-10, i * dt + 5e-10, (i * 5) / 100, i / 20):
                assert GT.pose_at(cmd, start, t, prof, starts) == exact, (kind, i, t)
        # the commands are 0 over steps 49 to 1249: 'ramp' stands from the end of step 49 to the start of step
        # 1250, both ends included; 'hold' from the start of step 49, and at the start of step 1250 it already
        # holds that step's command
        k0, k1 = (500, 12500) if kind == "device" else (490, 12499)
        for k in range(k0, k1 + 1):                                     # 200 Hz samples of the stop
            p = GT.pose_at(cmd, start, k / 200, prof, starts)
            assert p["v"] == 0 and p["w"] == 0, (kind, k)
            assert (p["x"], p["y"]) == (starts[50][0], starts[50][1]), (kind, k)
        grid_v = [GT.pose_at(cmd, start, k / 1000, prof, starts)["v"] for k in range(0, len(cmd) * 50 + 1, 7)]
        assert min(grid_v) >= 0


def test_ramp_matches_reference():
    rng = np.random.default_rng(3)
    for _ in range(200):
        x, y, psi = rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-3, 3)
        v0, v1 = rng.uniform(0, 0.5, 2)
        w0, w1 = rng.uniform(-1, 1, 2)
        got = GT.ramp_pose(x, y, psi, v0, w0, v1, w1, 0.05)
        n = 4096
        tau = np.linspace(0.0, 0.05, n + 1)
        p = psi + w0 * tau + 0.5 * (w1 - w0) / 0.05 * tau * tau
        v = v0 + (v1 - v0) / 0.05 * tau
        wts = np.ones(n + 1)
        wts[1:-1:2] = 4
        wts[2:-1:2] = 2
        rx = x + (0.05 / n) / 3 * np.sum(wts * v * np.cos(p))
        ry = y + (0.05 / n) / 3 * np.sum(wts * v * np.sin(p))
        assert abs(got[0] - rx) <= 1e-9 and abs(got[1] - ry) <= 1e-9
        assert got[2] == psi + w0 * 0.05 + 0.5 * ((w1 - w0) / 0.05) * 0.05 * 0.05


def test_device_close_to_browser():
    # the ramped plant follows the browser profile's path within a centimetre (the design's claim) and reaches the
    # same poses; its timing may shift by a few steps, so poses at equal times may lie several centimetres apart
    # (6.3 cm on this tour, 11 Dec 2026), which the ledger records; the user kept this path criterion on 11 Dec
    # 2026 after the plan's equal-time criterion (0.05 m) failed
    grid, start, goals, seed = device_case()
    b = GT.run_ground_tour(grid, start, goals, seed, profiles.profile("robot", "browser"))
    d = GT.run_ground_tour(grid, start, goals, seed, profiles.profile("robot", "device"))
    assert b["order"] == d["order"]
    tb, td = b["trajectory"], d["trajectory"]
    for gb, gd in zip(b["goals"], d["goals"]):
        assert gb["status"] == gd["status"] == "captured"
        (i0, i1), (j0, j1) = gb["traj_slice"], gd["traj_slice"]
        assert abs((i1 - i0) - (j1 - j0)) <= 5
        path = np.column_stack([tb["x"][i0:i1 + 1], tb["y"][i0:i1 + 1]])
        dense = np.vstack([path[:-1, None] + (path[1:, None] - path[:-1, None]) * np.linspace(0, 1, 9)[None, :-1, None]
                           ]).reshape(-1, 2)
        dense = np.vstack([dense, path[-1:]])
        for q in np.column_stack([td["x"][j0:j1 + 1], td["y"][j0:j1 + 1]]):
            assert np.min(np.hypot(*(dense - q).T)) <= 0.01, gb["id"]
        assert np.hypot(tb["x"][i1] - td["x"][j1], tb["y"][i1] - td["y"][j1]) <= 0.01


def test_tour_repeats():
    for kind in ("browser", "device"):
        prof = profiles.profile("robot", kind)
        assert same_result(GT.run_ground_tour(*device_case(), prof), GT.run_ground_tour(*device_case(), prof))


def test_wheel_speeds():
    prof = profiles.profile("robot", "device")
    b = 0.37559 * 1.5
    assert GT.wheel_speeds(0.5, 1.0, prof) == ((0.5 - 1.0 * b / 2) / 0.098, (0.5 + 1.0 * b / 2) / 0.098)
    assert GT.wheel_limit(prof) == (2.0 + 4.0 * b / 2) / 0.098
    import pytest
    with pytest.raises(ValueError):
        GT.wheel_speeds(0.5, 0.0, profiles.profile("robot", "browser"))
    with pytest.raises(ValueError):
        GT.wheel_limit(profiles.profile("robot", "browser"))
