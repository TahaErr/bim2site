"""M4 Task 12: the probe of the RTX LiDAR, the D455 product and moving captures (probe_lidar.py): its stage, its
engine-free evaluators on synthetic arrays (passing and failing cases), its record and its imports."""
import math

import numpy as np
import pytest

import probe_lidar as PL
from conftest import import_closure, loaded_on_import

ST = PL.probe_stage()


def test_probe_stage_spec():
    names = {p["name"] for p in ST["prims"]}
    assert names == {"floor", "wall", "column", "ring_east", "ring_west", "ring_north", "ring_south"}
    assert ST["wall_x"] == 4.0
    for p in ST["prims"]:
        assert p["path"].startswith("/World/Probe/") and len(p["centre"]) == 3 and len(p["size"]) == 3
        assert p["class"] in ("ground", "wall", "column")
    wall = PL.prim(ST, "wall")
    assert wall["centre"][0] - wall["size"][0] / 2 - ST["sensor"][0] == 4.0
    for name, axis, sign in (("ring_east", 0, 1), ("ring_west", 0, -1), ("ring_north", 1, 1), ("ring_south", 1, -1)):
        p = PL.prim(ST, name)                     # the ring's inner faces 8 m from the sensor, from the floor to 3 m
        inner = p["centre"][axis] - sign * p["size"][axis] / 2 - ST["sensor"][axis]
        assert abs(inner - sign * 8.0) <= 1e-12 and p["centre"][2] - p["size"][2] / 2 == 0.0
        assert p["centre"][2] + p["size"][2] / 2 == 3.0


def sweep_on_wall(n_ch=16, n_tk=1800, noise=0.0, seed=0, motion=0.0):
    """A synthetic sweep from the sensor: beams on a grid of elevations and azimuths; returns on the wall (x = 4) where
    the beam meets it, otherwise misses."""
    rng = np.random.default_rng(seed)
    el = np.radians(np.repeat(np.linspace(-15, 15, n_ch), n_tk))
    az = np.radians(np.tile(-180 + np.arange(n_tk) * 360 / n_tk, n_ch))
    d = np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    t = np.tile(np.arange(n_tk) / n_tk * 0.1, n_ch)
    wx = ST["wall_x"] - motion * t
    r = np.where(d[:, 0] > 0.1, wx / np.maximum(d[:, 0], 1e-9), np.nan)
    pts = d * r[:, None]
    wall = PL.prim(ST, "wall")
    half_y, z0, z1 = wall["size"][1] / 2, wall["centre"][2] - wall["size"][2] / 2 - ST["sensor"][2], \
        wall["centre"][2] + wall["size"][2] / 2 - ST["sensor"][2]
    hit = np.isfinite(r) & (np.abs(pts[:, 1]) < half_y) & (pts[:, 2] > z0) & (pts[:, 2] < z1)
    pts[~hit] = 0.0
    pts[hit] += d[hit] * rng.normal(0, noise, hit.sum())[:, None] if noise else 0.0
    prim = np.where(hit, wall["path"], "")
    return {"x": pts[:, 0].astype(np.float32), "y": pts[:, 1].astype(np.float32), "z": pts[:, 2].astype(np.float32),
            "channel": np.repeat(np.arange(n_ch), n_tk), "tick": np.tile(np.arange(n_tk), n_ch),
            "time_offset_ns": (t * 1e9).astype(np.int64), "normal": np.tile([-1.0, 0.0, 0.0], (n_ch * n_tk, 1)),
            "hit": hit, "prim": prim}


def test_check_counts():
    good = PL.check_counts(sweep_on_wall(), 16, 1800)
    assert good["ok"] and good["numbers"]["returns"] == 28800 and good["numbers"]["hits"] > 0
    short = sweep_on_wall(16, 1700)
    assert not PL.check_counts(short, 16, 1800)["ok"]
    nofield = sweep_on_wall()
    del nofield["normal"]
    assert not PL.check_counts(nofield, 16, 1800)["ok"]
    empty = sweep_on_wall()
    empty["normal"] = np.zeros((0, 3))           # aux data that were not filled
    assert not PL.check_counts(empty, 16, 1800)["ok"]


def test_check_ranges():
    assert PL.check_ranges(sweep_on_wall(), ST)["ok"]
    bad = PL.check_ranges(sweep_on_wall(noise=0.004, seed=2), ST)
    assert not bad["ok"] and bad["numbers"]["max_err_m"] > 1e-3


def test_check_ids():
    s = sweep_on_wall()
    assert PL.check_ids(s, ST)["ok"]
    wrong = dict(s)
    prim = s["prim"].copy()
    idx = np.nonzero(PL._on_wall_face(s, ST))[0]
    prim[idx[: max(1, len(idx) // 100)]] = "/World/Other"
    wrong["prim"] = prim
    res = PL.check_ids(wrong, ST)
    assert not res["ok"] and res["numbers"]["share"] < 0.999


def test_check_repeat():
    a, b = sweep_on_wall(), sweep_on_wall()
    assert PL.check_repeat(a, b)["ok"]
    b["x"] = b["x"].copy()
    b["x"][np.nonzero(b["hit"])[0][0]] += np.float32(1e-3)
    assert not PL.check_repeat(a, b)["ok"]
    c, d = sweep_on_wall(), sweep_on_wall()       # bit for bit on the returns valid in both: -0 differs from 0
    c["x"], d["x"] = c["x"].copy(), d["x"].copy()
    k0, k1 = np.nonzero(c["hit"])[0][:2]
    c["x"][k0] = d["x"][k0] = np.float32("nan")
    assert PL.check_repeat(c, d)["ok"]
    c["x"][k1] = np.float32(0.0)
    d["x"][k1] = np.float32(-0.0)
    assert not PL.check_repeat(c, d)["ok"]
    u, v = sweep_on_wall(), sweep_on_wall()       # a return valid in one sweep only is counted, not compared
    v["hit"], v["x"] = v["hit"].copy(), v["x"].copy()
    v["hit"][k1], v["x"][k1] = False, np.float32(0.0)
    res = PL.check_repeat(u, v)
    assert res["ok"] and res["numbers"]["returns_valid_in_one"] == 1
    assert res["numbers"]["valid_in_one_prims"] == {PL.prim(ST, "wall")["path"]: 1}
    g, h = sweep_on_wall(), sweep_on_wall()
    h["y"] = h["y"].copy()
    hit_idx = np.nonzero(h["hit"])[0]
    h["y"][hit_idx[:3]] += np.float32(2e-6)
    res = PL.check_repeat(g, h)["numbers"]
    assert res["returns_differing"] == 3 and 1e-6 < res["max_abs_diff_m"] < 3e-6
    e, f = sweep_on_wall(), sweep_on_wall()
    e["obj_id"] = np.array(["1"] * len(e["x"]))
    f["obj_id"] = np.array(["1"] * (len(f["x"]) - 1) + ["2"])
    assert not PL.check_repeat(e, f)["ok"]


def test_check_motion():
    moving = sweep_on_wall(motion=1.0)
    assert PL.check_motion(moving, ST, 1.0)["ok"]
    assert not PL.check_motion(moving, ST, 0.0)["ok"]          # the shift is 0.1 m by the sweep's end
    later = dict(moving, x=np.where(moving["hit"], moving["x"] - np.float32(0.4), moving["x"]))
    res = PL.check_motion(later, ST, 1.0)                       # 0.4 m nearer the wall: found by the prim
    assert res["ok"] and abs(res["numbers"]["x0_m"] - 0.4) <= 1e-5


def test_check_d455():
    f = 640 / math.tan(math.radians(43.5))
    k = {"width": 1280, "height": 720, "fx": f, "fy": f, "cx": 640.0, "cy": 360.0}
    depth, sem = PL.synthetic_d455(ST, k)
    res = PL.check_d455(depth, sem, k, ST)
    assert res["ok"] and abs(res["numbers"]["centre_m"] - 4.0) <= 1e-6
    off = depth.copy()
    off[360, 640] = 4.01
    assert not PL.check_d455(off, sem, k, ST)["ok"]


def test_check_first_capture():
    new, old = np.full((4, 4), 3.0), np.full((4, 4), 4.0)
    res = PL.check_first_capture(old, new, new, old)
    assert res["ok"] and res["numbers"]["first"] == "previous" and res["numbers"]["settle"] == "kept"
    assert not PL.check_first_capture(new, old, new, old)["ok"]
    assert PL.check_first_capture(np.full((4, 4), 9.0), new, new, old)["numbers"]["first"] == "other"


def test_probe_record_schema():
    checks = {f"check_{n}": {"ok": True, "numbers": {}} for n in range(1, 11)}
    code = {name: "0" * 64 for name in PL.CODE_FILES}
    rec = PL.make_record(1, {"motion_bvh": False}, checks, {"motion": "per_return_pose", "ids": "gmo"}, {"a.npz": "0"},
                         code)
    assert set(rec) == {"run", "settings", "checks", "decisions", "files", "code", "versions"}
    assert rec["decisions"]["motion"] in PL.MOTION_DECISIONS and rec["decisions"]["ids"] == "gmo"
    assert rec["code"] == code and "code_changed" in rec["settings"]   # hashed before the run, compared after it
    assert rec["settings"]["code_changed"] == sorted(PL.CODE_FILES)


def test_probe_imports():
    assert loaded_on_import("probe_lidar", ["isaacsim", "omni", "carb", "pxr"]) == []
    assert set(PL.CODE_FILES) == import_closure("probe_lidar.py")

def test_check_beams():
    s = sweep_on_wall()
    table = {"elevations_deg": list(np.linspace(-15, 15, 16)), "azimuths_deg": list(-180 + np.arange(1800) * 0.2)}
    res = PL.check_beams(s, table)
    assert res["ok"] and res["numbers"]["returns"] == 28800 and res["numbers"]["max_az_err_deg"] < 1e-3
    shifted = dict(s, tick=(s["tick"] + 5) % 1800)
    assert not PL.check_beams(shifted, table)["ok"]
    col = s["tick"].copy()
    twice = dict(s, column=np.where(np.arange(len(col)) == 1, col[0], col))      # a beam twice, one missing
    res = PL.check_beams(twice, table)
    assert not res["ok"] and res["numbers"]["duplicate_beams"] == 1 and res["numbers"]["beams_without_return"] == 1
    outside = dict(s, column=np.where(~s["hit"] & (np.arange(len(col)) == np.nonzero(~s["hit"])[0][0]), -180, col))
    res = PL.check_beams(outside, table)                                         # a miss outside the table
    assert not res["ok"] and res["numbers"]["returns_outside_table"] == 1
    assert PL.tick_to_column(np.array([180, 1260]), 0.25, 270.0).tolist() == [0, 1080]
    assert PL.tick_to_column(np.array([0, 1799]), 0.2, 360.0).tolist() == [0, 1799]


def test_tick_from_time():
    # VLP-16: 1800 ticks at 10 Hz (55.6 us each), 16 emitters spread over a tick; LMS111: time 0 is the rotor's
    # tick 0
    fire = [round(k * 1e9 / 18000 / 16) for k in range(16)]
    ticks = np.array([0, 1, 899, 1799])
    ch = np.array([0, 15, 7, 3])
    t_ns = np.array([c * 1e9 / 18000 + fire[k] for c, k in zip(ticks, ch)])
    assert PL.tick_from_time(t_ns, ch, fire, 10.0, 1800).tolist() == ticks.tolist()
    lms = PL.tick_from_time(np.array([180 * 1e9 / 36000, 1260 * 1e9 / 36000]), np.array([0, 0]), [0], 25.0, 1440)
    assert lms.tolist() == [180, 1260] and PL.tick_to_column(lms, 0.25, 270.0).tolist() == [0, 1080]


def lms_like(ring):
    """An LMS111-like sweep (one channel, 1081 columns over 270 deg) in firing order: 841 returns with their times
    (columns 60 to 900), then 240 with time 0 and the column -180 (the pinned run's sector edges). With ring every beam
    hits a square ring 8 m away; without it only the columns 200 to 299 hit a wall 4 m away."""
    az = -135.0 + np.arange(1081) * 0.25
    order = np.r_[np.arange(60, 901), np.arange(0, 60), np.arange(901, 1081)]
    timed = np.arange(1081) < 841
    t = np.where(timed, (order + 180) / 36000.0, 0.0)
    a = np.radians(az[order])
    if ring:
        hit = np.ones(1081, bool)
        r = 8.0 / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
    else:
        hit = (order >= 200) & (order < 300)
        r = np.where(hit, 4.0, np.nan)
    x, y = np.where(hit, r * np.cos(a), 0.0), np.where(hit, r * np.sin(a), 0.0)
    return {"x": x.astype(np.float32), "y": y.astype(np.float32), "z": np.zeros(1081, np.float32), "hit": hit,
            "channel": np.zeros(1081, np.int64), "column": np.where(timed, order, -180).astype(np.int64),
            "time_offset_ns": (t * 1e9).astype(np.int64), "prim": np.where(hit, "/World/Probe/Ring", ""),
            "normal": np.zeros((1081, 3))}, order


LMS_TABLE = {"elevations_deg": [0.0], "azimuths_deg": list(-135.0 + np.arange(1081) * 0.25)}


def test_place_beams_by_time_direction_and_elimination():
    misses, order = lms_like(ring=False)                 # the edge returns are misses: placed by elimination
    placed = PL.place_beams(misses, LMS_TABLE)
    p = placed["placement"]
    assert (p["by_time"], p["by_direction"], p["by_elimination"], p["unplaced"]) == (841, 0, 240, 0)
    assert p["time_zero"] == 240 and sorted(placed["column"].tolist()) == list(range(1081))
    assert PL.check_beams(placed, LMS_TABLE)["ok"]
    assert placed["column"][:841].tolist() == order[:841].tolist()
    hits, order = lms_like(ring=True)                    # time-zero hits: placed by their direction
    placed = PL.place_beams(hits, LMS_TABLE)
    p = placed["placement"]
    assert (p["by_time"], p["by_direction"], p["by_elimination"], p["unplaced"]) == (841, 240, 0, 0)
    assert placed["column"].tolist() == order.tolist() and PL.check_beams(placed, LMS_TABLE)["ok"]


def test_return_arrays_beam_order_and_misses():
    import labels
    s = sweep_on_wall(n_ch=4, n_tk=90)
    s["column"] = s["tick"]
    perm = np.random.default_rng(3).permutation(len(s["x"]))
    shuffled = {k: (v[perm] if isinstance(v, np.ndarray) and len(v) == len(perm) else v) for k, v in s.items()}
    arr = PL._return_arrays(shuffled, ST)
    key = arr["channel"].astype(np.int64) * 90 + arr["column"]
    assert np.all(np.diff(key) > 0)
    miss = ~arr["hit"]
    assert miss.any() and np.all(arr["element"][miss] == -1) and np.all(arr["cls"][miss] == labels.SKY)
    assert np.all(np.isnan(arr["points"][miss])) and np.all(arr["element"][~miss] == 1)
    twice = dict(shuffled, column=np.zeros(len(perm), np.int64))
    with pytest.raises(ValueError, match="one to one"):
        PL._return_arrays(twice, ST)


def moving_wall(model, speed=1.0, frame_dt=1.0 / 60.0, start=0.3):
    """Wall returns of a sensor moving at speed along +x from start, cast from the sweep's start pose ('held'), from
    its frame's pose ('frame') or from its own time's pose ('continuous')."""
    s = sweep_on_wall()
    t = s["time_offset_ns"] / 1e9
    travel = {"held": np.zeros_like(t), "frame": np.floor(t / frame_dt) * frame_dt, "continuous": t}[model]
    x = np.where(s["hit"], s["x"] - (start + speed * travel), s["x"]).astype(np.float32)
    return dict(s, x=x)


def test_motion_statement():
    for model, follows in (("held", "held"), ("frame", "stepped"), ("continuous", "continuous")):
        res = PL.motion_statement(moving_wall(model), ST, 1.0)
        assert res["follows"] == follows, (model, res)
    cont = PL.motion_statement(moving_wall("continuous"), ST, 1.0)
    assert abs(cont["slope_m_s"] - 1.0) <= 1e-3 and abs(cont["x0_m"] - 0.3) <= 1e-4
    held = PL.motion_statement(moving_wall("held"), ST, 1.0)
    assert abs(held["slope_m_s"]) <= 1e-3 and held["held_residual_max_m"] <= 1e-4
    ring = moving_wall("frame")                       # a ring return on the west face, 8 m behind, at the sweep's end
    for k in ("x", "y", "z", "hit", "prim", "time_offset_ns"):
        ring[k] = np.append(ring[k], {"x": np.float32(-8.0 - 0.3 - 0.099 // (1 / 60) / 60), "y": np.float32(0.0),
                                      "z": np.float32(0.5), "hit": True, "prim": PL.prim(ST, "ring_west")["path"],
                                      "time_offset_ns": 99_000_000}[k])
    both = PL.motion_statement(ring, ST, 1.0)
    assert both["plane_returns"] == PL.motion_statement(moving_wall("frame"), ST, 1.0)["plane_returns"] + 1
    assert both["follows"] == "stepped"


def test_check_step():
    base = sweep_on_wall()
    new = dict(base, x=np.where(base["hit"], base["x"] - np.float32(0.5), base["x"]).astype(np.float32))
    mixed = dict(base, x=np.where(base["hit"] & (base["time_offset_ns"] > 5e7), new["x"], base["x"]))
    res = PL.check_step([mixed, new], ST, 0.5)
    assert res["ok"] and res["numbers"]["settled_frame_needed"]
    shares = [s["share_new_pose"] for s in res["numbers"]["sweeps"]]
    assert 0.0 < shares[0] < 1.0 and shares[1] == 1.0
    assert not PL.check_step([mixed], ST, 0.5)["ok"] and not PL.check_step([], ST, 0.5)["ok"]
    assert not PL.check_step([new], ST, 0.5)["numbers"]["settled_frame_needed"]


def test_add_columns():
    import lidar_model as LM
    prof = LM.load("vlp16")
    s = sweep_on_wall()
    fire = np.asarray(PL.lidar_fire_times(prof), np.float64)
    assert len(fire) == 16
    s["time_offset_ns"] = np.rint(s["tick"] * 1e9 / 18000 + fire[s["channel"]]).astype(np.int64)
    true_tick = s["tick"].copy()
    s["tick"] = (s["tick"] + 1500) % 1800                    # the first frame's wrong tick labels of run 4
    out = PL.add_columns(s, prof)
    assert out["column"].tolist() == LM.column_of_tick(prof, true_tick).tolist()     # clockwise: (-tick) mod 1800
    assert (out["tick_column"] != out["column"]).all()


def test_tick_to_column_clockwise():
    """A clockwise full turn: tick k fires at 180 - k step, beam_table's column (-k) mod n (rear, left, front,
    right); a clockwise sector is refused, since no probe run has shown RTX's valid window under CW."""
    assert PL.tick_to_column(np.array([0, 450, 900, 1350]), 0.2, 360.0, "cw").tolist() == [0, 1350, 900, 450]
    assert PL.tick_to_column(np.array([0, 450, 900, 1350]), 0.2, 360.0).tolist() == [0, 450, 900, 1350]
    with pytest.raises(ValueError, match="clockwise"):
        PL.tick_to_column(np.array([180]), 0.25, 270.0, "cw")


def test_add_columns_cuts_a_sector():
    """A sector LiDAR's full turn (1440 ticks at 0.25 deg) cut to its 1081 columns from -135 to +135 deg."""
    import lidar_model as LM
    prof = LM.load("lms111")
    ticks = np.arange(1440)
    a = np.radians(ticks * 0.25 - 180.0)
    fire = np.asarray(PL.lidar_fire_times(prof), np.float64)
    sweep = {"x": (8 * np.cos(a)).astype(np.float32), "y": (8 * np.sin(a)).astype(np.float32),
             "z": np.zeros(1440, np.float32), "hit": np.ones(1440, bool), "channel": np.zeros(1440, np.int64),
             "tick": ticks, "time_offset_ns": np.rint(ticks * 1e9 / 36000 + fire[0]).astype(np.int64),
             "normal": np.zeros((1440, 3)), "prim": np.array(["/World/Probe/RingEast"] * 1440),
             "obj_id": np.array(["1"] * 1440), "timestamp_ns": 5}
    out = PL.add_columns(sweep, prof)
    assert len(out["x"]) == 1081 and out["column"].tolist() == list(range(1081))
    assert out["timestamp_ns"] == 5 and out["prim"].shape == (1081,) and out["normal"].shape == (1081, 3)
    table = LM.beam_table(prof)
    assert PL.check_beams(PL.place_beams(out, table), table)["ok"]


def test_gmo_arrays_copy_the_buffer():
    """The engine reuses its output buffer from frame to frame: a captured sweep keeps its own copy of every array."""
    from types import SimpleNamespace
    n = 6
    buf = {"x": np.arange(1, n + 1, dtype=np.float32), "y": np.zeros(n, np.float32), "z": np.ones(n, np.float32),
           "channelId": np.zeros(n, np.uint32), "tickId": np.arange(n, dtype=np.uint32),
           "timeOffsetNs": np.arange(n, dtype=np.int64), "hitNormals": np.zeros(3 * n, np.float32),
           "flags": np.full(n, 64, np.uint8)}
    gmo = SimpleNamespace(numElements=n, timestampNs=7, objId=b"", **buf)
    arr = PL._gmo_arrays(gmo, {}, lambda raw: [0] * n)
    for a in buf.values():
        a[...] = 99                                   # the next frame overwrites the buffer
    assert arr["x"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] and arr["z"].tolist() == [1.0] * n
    assert arr["normal"].tolist() == [[0.0, 0.0, 0.0]] * n and arr["tick"].tolist() == list(range(n))
    assert arr["flags"].tolist() == [64] * n and arr["time_offset_ns"].tolist() == list(range(n))


def test_check_ids_with_column_returns():
    """Check 3 counts the column's returns as well as the wall's."""
    s = sweep_on_wall(n_ch=4, n_tk=90)
    col = PL.prim(ST, "column")
    n = 12
    extra = {"x": np.full(n, 2.3, np.float32), "y": np.linspace(0.32, 0.68, n).astype(np.float32),
             "z": np.linspace(-0.9, 1.9, n).astype(np.float32), "hit": np.ones(n, bool),
             "prim": np.array([col["path"]] * n)}
    both = {k: np.concatenate([np.asarray(s[k]), extra[k]]) for k in extra}
    res = PL.check_ids(both, ST)
    assert res["ok"] and res["numbers"]["returns"] == int(PL._on_wall_face(s, ST).sum()) + n
    wrong = dict(both, prim=both["prim"].copy())
    wrong["prim"][-1] = PL.prim(ST, "wall")["path"]
    assert not PL.check_ids(wrong, ST)["ok"]


def test_check_d455_edge_and_class():
    """Check 7 fails on a wall edge 3 px off and on a wrong class at the centre."""
    import labels
    f = 640 / math.tan(math.radians(43.5))
    k = {"width": 1280, "height": 720, "fx": f, "fy": f, "cx": 640.0, "cy": 360.0}
    depth, sem = PL.synthetic_d455(ST, k)
    cols = np.nonzero(np.abs(depth[360] - 4.0) <= 0.01)[0]
    edge = depth.copy()
    edge[360, cols[0]:cols[0] + 3] = np.inf
    res = PL.check_d455(edge, sem, k, ST)
    assert not res["ok"] and res["numbers"]["edge_err_px"] >= 3.0
    other = np.asarray(sem).copy()
    other[360, 640] = labels.CODE["column"]
    assert not PL.check_d455(depth, other, k, ST)["ok"]
