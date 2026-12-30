"""M4 Task 9: odometry and path length (odometry.py): the browser's Odometry ported bit for bit (checked against
sensors.js in node), the device odometry's two-part model (systematic errors of the robot and of the tour, random error
per side travel), its integration, the square test and the records."""
import math

import numpy as np

import ground_tour as GT
import jsmath
import jsnum
import odometry as O
import profiles
import trajectory as T
from conftest import M4_FROZEN_PREFIXES, SPECIAL_NUMBERS, needs_node, run_node
from test_ground_tour import room_grid
from test_jsnum import same_number
from test_trajectory import FlatWorld, drone_content, robot_content

DEV = profiles.profile("robot", "device")
B = 0.37559 * 1.5
META = {"tour": "odo", "seed": 1, "inputs": {}, "dataset": "synthetic", "draw": "d0"}


def special(v):
    return SPECIAL_NUMBERS.get(v, v) if isinstance(v, str) else v


def scripted_ops():
    rng = np.random.default_rng(21)
    ops = [["reset", 1.0, 2.0, 0.5], ["ground", 0.4, 0.1, 0.05], ["ground", 0.0, 0.0, 0.05],
           ["ground", 0.3, -0.2, 0], ["ground", 0.3, -0.2, "NaN"], ["path", 0.7], ["path", -1.0],
           ["path", "Infinity"], ["reset", -3.0, 4.0, -2.5], ["reset", "-0", 0.5, "-0"], ["ground", 0.3, "-0", 0.05],
           ["ground", 0.2, "Infinity", 0.05], ["reset", 1.5, "-0", 0.25]]
    for k in range(200):
        if k % 70 == 69:
            ops.append(["reset", *map(float, rng.uniform(-5, 5, 2)), float(rng.uniform(-3, 3))])
        ops.append(["ground", float(rng.uniform(-0.1, 0.5)), float(rng.uniform(-1, 1)),
                    float(rng.choice([0.05, 0.016, 0.033]))])
    return ops


@needs_node
def test_odometry_browser_matches_node(tmp_path):
    ops = scripted_ops()
    resp = run_node("sensors_ref.mjs", {"fn": "odometry", "seed": 20261136, "ops": ops}, tmp_path)
    assert resp["sensors_sha256"][:16] == M4_FROZEN_PREFIXES["sensors_sha256"]
    odo = O.Odometry(jsnum.mulberry32(20261136))
    for op, want in zip(ops, resp["results"]):
        args = [special(v) for v in op[1:]]
        {"reset": odo.reset, "ground": odo.step_ground, "path": odo.step_path}[op[0]](*args)
        got = [odo.x, odo.y, odo.yaw, odo.dist, odo.scale, odo.bias]
        assert len(got) == len(want) and all(same_number(a, b) for a, b in zip(got, want)), (op, got, want)


def test_record_layout():
    rc = robot_content("browser")
    b = O.browser_record(rc, 77)
    assert set(b) == {"arrays", "meta"} and set(b["arrays"]) == {"t", "x", "y", "yaw", "dist", "pos_err"}
    assert set(b["meta"]) == {"seed_root", "seed", "scale", "bias"} and b["meta"]["seed_root"] == "odometry_browser"
    t = rc["arrays"]["t"]
    steps = len(rc["arrays"]["cmd"])
    np.testing.assert_array_equal(b["arrays"]["t"], t[::10][:steps + 1])
    assert b["arrays"]["dist"][0] == 0.0 and b["arrays"]["pos_err"][0] == 0.0
    d = O.device_record(robot_content(), DEV, 77)
    assert set(d["arrays"]) == {"t", "x", "y", "yaw", "dist", "pos_err"}
    assert d["meta"]["seed_root"] == "odometry_device" and d["meta"]["seed"] == [jsnum.seed_for(77, "odometry_device")]
    assert d["meta"]["platform_seed_root"] == "odometry_platform"
    assert d["meta"]["platform_seed"] == [jsnum.seed_for(DEV["odometry"]["platform_seed"], "odometry_platform")]
    assert {"scale", "diameter_diff", "robot_track_factor", "track_factor", "kappa_m", "track_m",
            "diameter_diff_sign"} <= set(d["meta"])
    assert d["meta"]["robot_track_factor"] == O.platform_errors(DEV)["robot_track_factor"]
    assert d["arrays"]["t"][0] == 0.0 and d["arrays"]["dist"][0] == 0.0 and d["arrays"]["pos_err"][0] == 0.0
    drone = profiles.profile("drone", "device")
    for rec in (O.browser_record(drone_content(), 77), O.device_record(drone_content(), drone, 77)):
        assert set(rec["arrays"]) == {"t", "dist"} and rec["meta"] == {} and rec["arrays"]["dist"][0] == 0.0


def test_platform_errors_fixed():
    odo = DEV["odometry"]
    a = O.device_params(DEV, np.random.default_rng([1]))
    b = O.device_params(DEV, np.random.default_rng([2]))
    pe = O.platform_errors(DEV)
    assert set(pe) == {"scale", "diameter_diff", "robot_track_factor"}
    for key in pe:
        assert a[key] == b[key] == pe[key], key
    s = jsnum.seed_for(20261211, "odometry_platform")
    g2 = np.random.default_rng([s]).standard_normal(2)          # the draw before the split: scale and diameter keep it
    assert (pe["scale"], pe["diameter_diff"]) == (1.0 + odo["scale_sigma"] * float(g2[0]),
                                                  odo["diameter_sigma"] * float(g2[1]))
    g3 = np.random.default_rng([s]).standard_normal(3)
    assert pe["robot_track_factor"] == odo["track_mean"] + odo["track_robot_sigma"] * float(g3[2])
    assert a["track_factor"] != b["track_factor"]
    lo, hi = odo["track_clip"]
    assert lo <= a["track_factor"] <= hi and a["track_m"] == B and a["kappa_m"] == odo["kappa_m"]
    other = dict(DEV, odometry=dict(odo, platform_seed=1))
    assert O.platform_errors(other) != O.platform_errors(DEV)


def test_track_factor_two_parts():
    odo = DEV["odometry"]
    lo, hi = odo["track_clip"]
    robot = O.platform_errors(DEV)["robot_track_factor"]
    ref = np.random.default_rng([7])
    g = float(ref.standard_normal())
    rng = np.random.default_rng([7])
    assert O.device_params(DEV, rng)["track_factor"] == min(max(robot * (1.0 + odo["track_tour_sigma"] * g), lo), hi)
    assert rng.bit_generator.state == ref.bit_generator.state     # the tour's part takes one draw from the tour stream
    tours = [O.device_params(DEV, np.random.default_rng([seed])) for seed in range(4000)]
    assert all(p["robot_track_factor"] == robot for p in tours)
    rel = np.array([p["track_factor"] / robot - 1.0 for p in tours])
    assert abs(np.std(rel) / odo["track_tour_sigma"] - 1.0) <= 0.05
    assert abs(np.mean(rel)) <= 4 * odo["track_tour_sigma"] / math.sqrt(len(rel))
    high = dict(DEV, odometry=dict(odo, track_mean=1.3))
    low = dict(DEV, odometry=dict(odo, track_mean=0.7))
    hp, lp = O.device_params(high, np.random.default_rng([7])), O.device_params(low, np.random.default_rng([7]))
    assert (hp["track_factor"], lp["track_factor"]) == (hi, lo)      # the clip acts on the tour's track factor
    assert hp["robot_track_factor"] > hi and lp["robot_track_factor"] < lo   # the robot's part is recorded as drawn


def test_device_record_one_stream():
    content = robot_content()
    rec = O.device_record(content, DEV, 77)
    rng = np.random.default_rng([jsnum.seed_for(77, "odometry_device")])     # the stream that the meta names
    p = O.device_params(DEV, rng)
    ds, dyaw = O.device_increments(*O.side_travel(content), p, rng)           # the same stream, after the tour's part
    x0, y0, psi0 = (float(v) for v in content["meta"]["start"])
    for key, want in zip(("x", "y", "yaw"), O.integrate(x0, y0, psi0, ds, dyaw)):
        np.testing.assert_array_equal(rec["arrays"][key], want)
    assert (rec["meta"]["track_factor"], rec["meta"]["seed"]) == (p["track_factor"],
                                                                 [jsnum.seed_for(77, "odometry_device")])


def long_content(kind):
    prof = profiles.profile("robot", kind)
    grid = room_grid(boundary=((0.0, 0.0), (60.0, 0.0), (60.0, 6.0), (0.0, 6.0)))
    res = GT.run_ground_tour(grid, (2.0, 3.0, 0.0), [{"id": "far", "x": 56.0, "y": 3.0, "psi": 0.0}], 3, prof)
    return T.from_ground(res, tuple(res["start"]), prof, META, FlatWorld(), 1)


def test_position_error_grows():
    for kind in ("browser", "device"):
        content = long_content(kind)
        near, far = [], []
        for seed in range(20):
            rec = O.browser_record(content, seed) if kind == "browser" else O.device_record(content, DEV, seed)
            dist, err = rec["arrays"]["dist"], rec["arrays"]["pos_err"]
            assert dist[-1] >= 50.0
            near.append(err[np.searchsorted(dist, 5.0)])
            far.append(err[np.searchsorted(dist, 50.0)])
        assert np.mean(far) > np.mean(near), kind


def test_device_values_derived():
    odo = DEV["odometry"]
    assert odo["diameter_sigma"] == 0.004 * B / 0.5 and odo["kappa_m"] == 0.01 ** 2 * 0.05 * B ** 2 / (2 * 0.5)
    assert round(odo["diameter_sigma"], 7) == 0.0045071 and float(f"{odo['kappa_m']:.4e}") == 1.5870e-6


def params(scale=1.0, dd=0.0, tf=1.0, kappa=0.0):
    return {"scale": scale, "diameter_diff": dd, "track_factor": tf, "kappa_m": kappa, "track_m": B}


def straight(length, n):
    return np.full(n, length / n), np.full(n, length / n)


def turn(angle, m):
    t = B * (angle / m) / 2
    return np.full(m, -t), np.full(m, t)


def test_straight_and_turn_identities():
    rng = np.random.default_rng(0)
    for dd in (0.0045, -0.0045):
        for tf in (1.05, 0.95):
            p = params(1.01, dd, tf)
            ds, dyaw = O.device_increments(*straight(10.0, 4000), p, rng)
            assert abs(math.fsum(ds) - 1.01 * 10) <= 1e-12 * 1.01 * 10
            assert abs(math.fsum(dyaw) - 1.01 * dd * 10 / B) <= 1e-12 * abs(1.01 * dd * 10 / B)
            ds, dyaw = O.device_increments(*turn(math.pi / 2, 2000), p, rng)
            assert abs(math.fsum(dyaw) - tf * 1.01 * math.pi / 2) <= 1e-12 * (tf * 1.01 * math.pi / 2)
            want = 1.01 * dd * tf * B * math.pi / 8
            assert abs(math.fsum(ds) - want) <= 1e-12 * abs(want)


def test_track_factor_only_in_turns():
    rng = np.random.default_rng(0)
    p = params(tf=1.05)
    assert math.fsum(O.device_increments(*straight(10.0, 1000), p, rng)[1]) == 0.0
    err = math.fsum(O.device_increments(*turn(2 * math.pi, 4000), p, rng)[1]) - 2 * math.pi
    assert abs(err - 0.05 * 2 * math.pi) <= 1e-12 * (0.05 * 2 * math.pi)


def standing_content():
    cmds = [(min(0.3, 0.025 * (k + 1)), 0.0) for k in range(160)]
    cmds += [(max(0.0, 0.3 - 0.025 * (k + 1)), 0.0) for k in range(12)]
    cmds += [(0.0, 0.0)] * 1200
    cmds += [(0.0, min(0.5, 0.1 * (k + 1))) for k in range(20)]
    cmds += [(0.0, max(0.0, 0.5 - 0.1 * (k + 1))) for k in range(5)]
    cmds += [(min(0.2, 0.025 * (k + 1)), 0.0) for k in range(60)] + [(max(0.0, 0.2 - 0.025 * (k + 1)), 0.0)
                                                                      for k in range(8)]
    res = {"start": [1.0, 1.0, 0.0], "commands": np.array(cmds, float), "goals": [], "script_sha256": None}
    return T.from_ground(res, (1.0, 1.0, 0.0), DEV, META, FlatWorld(), 1)


def test_no_error_while_standing():
    content = standing_content()
    rec = O.device_record(content, DEV, 5)
    a = rec["arrays"]
    wheel = content["arrays"]["wheel"]
    still = [k for k in range(1, len(wheel)) if np.all(wheel[k - 1] == 0.0) and np.all(wheel[k] == 0.0)]
    assert len(still) >= 1200 * 10 - 20
    meta = rec["meta"]
    assert meta["scale"] != 1.0 and meta["diameter_diff"] != 0.0 and meta["track_factor"] != 1.0 and meta["kappa_m"] > 0
    for k in still:
        for key in ("x", "y", "yaw", "pos_err"):
            assert a[key][k] == a[key][k - 1], (key, k)


def test_random_error_grows_with_travel():
    kappa = DEV["odometry"]["kappa_m"]
    rng = np.random.default_rng(9)
    for step in (0.00125, 0.0025, 0.005):
        n = int(round(10.0 / step))
        for tf in ((1.0, 0.85, 1.15) if step == 0.0025 else (1.0,)):
            heads, travels = [], []
            for _ in range(4000):
                ds, dyaw = O.device_increments(*straight(10.0, n), params(tf=tf, kappa=kappa), rng)
                heads.append(np.sum(dyaw))
                travels.append(np.sum(ds))
            assert abs(np.var(heads) / (2 * kappa * 10 / B ** 2) - 1) <= 0.10, (step, tf)
            if tf == 1.0:
                assert abs(np.var(travels) / (kappa * 10 / 2) - 1) <= 0.10, step
    for tf in (0.85, 1.0, 1.15):
        heads = [np.sum(O.device_increments(*turn(math.pi / 2, 400), params(tf=tf, kappa=kappa), rng)[1])
                 for _ in range(4000)]
        assert abs(np.var(heads) / (kappa * tf * math.pi / (2 * B)) - 1) <= 0.10, tf


def test_noise_free_matches_trajectory():
    content = robot_content()
    left, right = O.side_travel(content)
    ds, dyaw = O.device_increments(left, right, params(), np.random.default_rng(0))
    x0, y0, psi0 = content["meta"]["start"]
    x, y, yaw = O.integrate(x0, y0, psi0, ds, dyaw)
    a = content["arrays"]
    psi = np.array([T.evaluate(content, float(t))["psi"] for t in a["t"]])
    assert np.abs((yaw - psi + math.pi) % (2 * math.pi) - math.pi).max() <= 1e-9
    h = 1.0 / T.SAMPLE_HZ
    limit = 1e-6
    for k in range(len(a["t"]) - 1):
        terms = []
        for j in (k, k + 1):
            row = T.evaluate(content, float(a["t"][j]))
            v, w = float(np.hypot(row["v"][0], row["v"][1])), float(row["omega_b"][2])
            acc = float(row["a"][0] * math.cos(row["psi"]) + row["a"][1] * math.sin(row["psi"]))
            terms.append(abs(acc * w - v * row["alpha"]))
        limit += max(terms) * h ** 3 / 12
    assert np.hypot(x - a["p"][:, 0], y - a["p"][:, 1]).max() <= limit


def test_umbmark_recovers_small_errors():
    for dd, tf in ((0.00045, 1.005), (-0.00045, 0.995)):
        u = O.umbmark(params(dd=dd, tf=tf, kappa=1.0, scale=1.3))
        assert abs((u["track_factor_rec"] - 1) / (tf - 1) - 1) <= 0.05
        assert abs(u["diameter_diff_rec"] / dd - 1) <= 0.05
        assert set(u) >= {"cw", "ccw", "e_max", "a", "gamma", "track_factor_rec", "diameter_diff_rec"}
        for run in ("cw", "ccw"):
            assert -math.pi < u[run]["yaw"] <= math.pi
        assert u["e_max"] == max(math.hypot(u[r]["x"], u[r]["y"]) for r in ("cw", "ccw"))
    base = O.umbmark(params(dd=0.00045, tf=1.005))
    scaled = O.umbmark(params(dd=0.00045, tf=1.005), scale=1.01)          # the scale from the argument only
    assert scaled["e_max"] != base["e_max"]
    assert abs((scaled["track_factor_rec"] - 1) / (1.01 * 1.005 - 1) - 1) <= 0.05      # k_rec = k s to first order


def test_drone_path_length():
    content = drone_content()
    rec = O.browser_record(content, 3)
    p = content["arrays"]["p"]
    total = 0.0
    want = [0.0]
    for k in range(1, len(p)):
        d = jsmath.js_hypot_n(*(float(v) for v in p[k] - p[k - 1]))
        total = total + d if d > 0 and math.isfinite(d) else total
        want.append(total)
    np.testing.assert_array_equal(rec["arrays"]["dist"], want)
    np.testing.assert_array_equal(O.device_record(content, profiles.profile("drone", "device"), 3)["arrays"]["dist"],
                                  want)


def test_odometry_repeats():
    for content, rec in ((robot_content("browser"), O.browser_record), (robot_content(), None)):
        if rec is None:
            r1, r2 = O.device_record(content, DEV, 8), O.device_record(content, DEV, 8)
        else:
            r1, r2 = rec(content, 8), rec(content, 8)
        for key in r1["arrays"]:
            np.testing.assert_array_equal(r1["arrays"][key], r2["arrays"][key])
        assert r1["meta"] == r2["meta"]
