"""M4 Task 19: the sensor outputs of the tour runs (sensor_out.py) on synthetic run folders: every output and its
record, the seeded noise, the pairing of a colour run with its flat run, the placement of each LiDAR return by the
run's decision (the pose of the render frame that fired its tick, under frame_pose and held_pose), and from the M4
addendum (12 Dec 2026) the labels on coplanar faces taken from the flat run's tie run by the tie rule."""
import json
import math
import os

import numpy as np
import pytest

import depth_cam
import labels
import lidar_model
import m4_paths
import paths as P
import pointmap
import profiles
import readouts
import sensor_out as S
from conftest import import_closure, loaded_on_import

VARIANT, TOUR, SEED, STEP = "full", "test_tour", 7, 50
SUN = {"sun_elevation": 45.0, "sun_azimuth": 120.0}
H, W = 8, 12                                                     # small images: the top left part of the camera's
WALL, GROUND = "/World/Building/Storey_0/E0005", "/World/Ground"
SLAB = "/World/Building/Storey_0/E0002"                        # the slab that the tie pass shows on coplanar faces
DRAW = {"path_value": {GROUND: 0, WALL: 6, SLAB: 3}}
IDS = {6: {"element": 5, "role": "wall", "state": "concrete"}, 3: {"element": 2, "role": "slab", "state": "concrete"}}
LIDARS = {"lms111": 25.0, "ugv_3d": 10.0}                        # a 2D and a 3D LiDAR, both dividing 1/50 s


def cam_pose(i):
    return {"x": float(i), "y": 0.0, "z": 1.43, "h": None, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}


def content(n=3, sweeps=None, duration=1.0):
    """A synthetic tour: n camera and D455 samples at 0, 0.2, 0.4 s, and the LiDARs' sweeps over 0.2 s."""
    sweeps = sweeps or {name: int(round(0.2 * rate)) for name, rate in LIDARS.items()}
    t = [0.2 * i for i in range(n)]
    rows = [[i, 0, 1.43, np.nan, 0, 0, 0] for i in range(n)]
    arrays = {"cam_sample_t": np.array(t), "cam_sample_pose": np.array(rows, np.float64)}
    arrays["d455_t"] = arrays["cam_sample_t"].copy()
    arrays["d455_pose"] = arrays["cam_sample_pose"].copy()
    lidars = {}
    for name, rate in LIDARS.items():
        spans, offsets, rows = [], [0], []
        for i in range(sweeps[name]):
            t0, t1 = i / rate, (i + 1) / rate
            for tt in (t0, t1):
                rows.append([tt, 2.0 * tt, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0])
            spans.append((t0, t1))
            offsets.append(len(rows))
        arrays[f"lidar_{name}_span"] = np.array(spans, np.float64).reshape(-1, 2)
        arrays[f"lidar_{name}_offsets"] = np.array(offsets, np.int64)
        arrays[f"lidar_{name}_poses"] = np.array(rows, np.float64).reshape(-1, 8)
        lidars[name] = {"rate_hz": rate, "mount": [0.3, 0.0, 0.25], "sweeps": sweeps[name]}
    meta = {"format": "m4-trajectory-1", "tour": TOUR, "seed": SEED, "kind": "device", "vehicle": "robot",
            "storey": 0, "floor_tops": [0.0], "lidars": lidars, "duration_s": duration, "dataset": "gercekci-v2",
            "draw": "c040_d02", "profile": {"radius": 0.3}}
    return {"meta": meta, "arrays": arrays}


def pose_at(t):
    return {"p": np.array([2.0 * t, 0.0, 0.0]), "q": np.array([1.0, 0.0, 0.0, 0.0]), "psi": 0.0, "storey": 0}


def sweep_file(name, i, hits=True):
    """The stored RETURN_ARRAYS of sweep i: every beam meets a wall 5 m out along its direction, at its tick's time."""
    prof = lidar_model.load(name)
    table = lidar_model.beam_table(prof)
    el = np.radians(np.asarray(table["elevations_deg"], np.float64))
    az = np.radians(np.asarray(table["azimuths_deg"], np.float64))
    ch, col = np.meshgrid(np.arange(len(el)), np.arange(len(az)), indexing="ij")
    ch, col = ch.ravel(), col.ravel()
    d = np.column_stack([np.cos(el[ch]) * np.cos(az[col]), np.cos(el[ch]) * np.sin(az[col]), np.sin(el[ch])])
    ticks = int(round(360 / float(prof["h_res_deg"])))
    tick = col + lidar_model.sector_first_tick(prof)
    hit = np.full(len(ch), hits)
    hit[::7] = False                                                # some misses
    pts = (d * 5.0).astype(np.float32)
    pts[~hit] = np.nan
    return {"points": pts, "ranges": np.where(hit, 5.0, np.nan), "channel": ch.astype(np.int32),
            "column": col.astype(np.int32), "time_offset_s": tick / (float(prof["rate_hz"]) * ticks),
            "cos_incidence": np.where(hit, 0.9, np.nan), "element": np.where(hit, 5, -1).astype(np.int64),
            "cls": np.where(hit, 4, 255).astype(np.int32), "hit": hit}


def renumbered(sem, inst, maps):
    """The same labels under other ids: each id k of the maps becomes 10 + k, as another capture session may number
    them; returns (sem, inst, maps)."""
    out = {kind: {str(10 + int(k)): v for k, v in m.items()} for kind, m in maps.items()}
    return (np.asarray(sem) + 10).astype(np.uint32), (np.asarray(inst) + 10).astype(np.uint32), out


def tie_sweep(arrays):
    """The tie run's sweep of a flat sweep with relabel: every third hit shows the slab 0.5 mm farther (coplanar), the
    next hit shows it 5 cm farther (another surface); everything else as in the flat sweep."""
    out = {k: np.array(v, copy=True) for k, v in arrays.items()}
    idx = np.arange(len(out["hit"]))
    for k, gap in ((0, 0.0005), (1, 0.05)):
        sel = out["hit"] & (idx % 3 == k)
        out["element"][sel], out["cls"][sel] = 2, labels.CODE["slab"]
        out["ranges"][sel] = out["ranges"][sel] + gap
    return out


def frames_file(sweeps, mode="moving"):
    """frames.npz of the plan's frames: frame f's sensor pose moves 0.1 m along x per frame (held per sweep in hold)."""
    count = max(int(round(sweeps[n] * STEP / LIDARS[n])) for n in LIDARS)
    out = {"t_start": np.arange(count) / STEP, "t_end": (np.arange(count) + 1) / STEP, "drain": np.zeros(count, bool),
           "timeline_t": (np.arange(count) + 1) / STEP}
    for name, rate in LIDARS.items():
        n = int(round(STEP / rate))
        poses = np.zeros((count, 7))
        for f in range(count):
            g = (f // n) * n if mode == "hold" else f
            poses[f] = [0.1 * g, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0]
        out[f"{name}_t_pose"] = np.arange(count) / STEP
        out[f"{name}_pose"] = poses
    return out


def write_run(pass_="flat", mode="moving", n=3, placement="frame_pose", d455=True, lidar=True, skip=(), hdr=0.5,
              pose_shift=0.0, extra=None, tie=True, relabel=False, renumber=False):
    """A synthetic run folder of replay.py's layout (run.json last, extra's keys added to it); returns its path. A flat
    run gets its tie run (pass 'tie', the same samples, D455 frames and sweeps) beside it unless tie is False; the tie
    run shows what the flat run shows, or with relabel the slab on coplanar faces: the camera's row 4 at 0.4 mm and row
    5 at 5 cm from the flat depth, the D455's row 1 at 0.5 mm and row 2 at 5 cm, and every third hit of each sweep at
    0.5 mm and the next at 5 cm. With renumber the tie run's camera and D455 frames number their ids otherwise (each
    frame's own labels.json maps them), as two capture sessions may."""
    if pass_ == "flat" and tie:
        write_run("tie", mode, n, placement, d455, lidar, skip, hdr, pose_shift, extra, relabel=relabel,
                  renumber=renumber)
    folder = m4_paths.m4_folder("tour_runs", VARIANT, TOUR, f"{pass_}-{mode}")
    os.makedirs(folder)
    sem = np.zeros((H, W), np.uint32)
    inst = np.zeros((H, W), np.uint32)
    sem[4:, :], inst[4:, :] = 1, 1                                    # the lower half shows the wall
    depth = np.full((H, W), np.inf, np.float32)
    depth[4:, :] = 3.0
    maps = {"semantic": {"0": {"class": "BACKGROUND"}, "1": {"class": "wall"}},
            "instance": {"0": "BACKGROUND", "1": WALL}}
    if pass_ == "tie" and relabel:
        maps["semantic"]["2"], maps["instance"]["2"] = {"class": "slab"}, SLAB
        sem[4:6, :], inst[4:6, :] = 2, 2
        depth[4, :], depth[5, :] = 3.0004, 3.05
    if pass_ == "tie" and renumber:
        sem, inst, maps = renumbered(sem, inst, maps)
    for i in range(n):
        if i in skip:
            continue
        target = os.path.join(folder, "camera", str(i))
        os.makedirs(target)
        record = {"key": str(i), "index": i, "t": 0.2 * i, "capture_t": 0.2 * i, "pose": cam_pose(i + pose_shift)}
        if pass_ in ("flat", "tie"):
            files = {"labels.npz": P.npz_bytes(sem=sem, inst=inst, depth=depth),
                     "labels.json": P.json_bytes(maps), f"{pass_}.json": P.json_bytes(record)}
        else:
            h = np.full((H, W, 4), hdr * (1 + i), np.float16)
            files = {"raw.npz": P.npz_bytes(rgba=np.zeros((H, W, 4), np.uint8), sem=sem, inst=inst, depth=depth),
                     "hdr.npy": P.npy_bytes(h), "labels.json": P.json_bytes(maps),
                     "meta.json": P.json_bytes(dict(record, exposure=None, sun=SUN))}
        for name, data in files.items():
            P.write_new(os.path.join(target, name), data)
    run = {"tour": TOUR, "variant": VARIANT, "pass": pass_, "mode": mode, "dataset": "gercekci-v2", "draw": "c040_d02",
           "samples": n, "d455": 0, "sweeps": {}, "frames": 0, "step_hz": None, "placement": None}
    if pass_ in ("flat", "tie") and d455:
        os.makedirs(os.path.join(folder, "d455"))
        for i in range(n):
            dd = np.full((6, 10), 2.0, np.float32)
            dd[0, 0], dd[0, 1] = np.inf, 0.3
            ds, di = np.ones((6, 10), np.uint32), np.ones((6, 10), np.uint32)
            if pass_ == "tie" and relabel:
                ds[1:3], di[1:3] = 2, 2
                dd[1], dd[2] = 2.0005, 2.05
            if pass_ == "tie" and renumber:
                ds, di, _ = renumbered(ds, di, maps)
            P.write_new(os.path.join(folder, "d455", f"{i}.npz"), P.npz_bytes(depth=dd, sem=ds, inst=di))
            P.write_new(os.path.join(folder, "d455", f"{i}.json"), P.json_bytes({
                "semantic": maps["semantic"], "instance": maps["instance"], "t": 0.2 * i,
                "pose": cam_pose(i + pose_shift)}))
        run["d455"] = n
    if pass_ in ("flat", "tie") and lidar and mode != "static":
        sweeps = {name: int(round(0.2 * rate)) for name, rate in LIDARS.items()}
        for name in LIDARS:
            os.makedirs(os.path.join(folder, "lidar", name))
            for i in range(sweeps[name]):
                arrays = sweep_file(name, i)
                if pass_ == "tie" and relabel:
                    arrays = tie_sweep(arrays)
                P.write_new(os.path.join(folder, "lidar", name, f"{i}.npz"), P.npz_bytes(**arrays))
        fr = frames_file(sweeps, mode)
        P.write_new(os.path.join(folder, "frames.npz"), P.npz_bytes(**fr))
        run.update(sweeps=sweeps, frames=len(fr["t_start"]), step_hz=STEP, placement=placement)
    run.update(extra or {})
    P.write_new(os.path.join(folder, "run.json"), P.json_bytes(run))
    return folder


@pytest.fixture
def isx(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    return tmp_path


def run_flat(folder, **kw):
    return S.run(folder, content=content(), draw=DRAW, ids=IDS, pose_at=pose_at, **kw)


# ------------------------------------------------------------------------------------------------------------ tests

def test_outputs_from_synthetic_run(isx, monkeypatch):
    """Every output of a flat moving run is written, out.json last, and nothing is ever overwritten."""
    folder = write_run()
    order = []
    real = P.write_new
    monkeypatch.setattr(P, "write_new", lambda path, data: (order.append(path), real(path, data)))
    rec = run_flat(folder)
    out = os.path.join(folder, "out")
    names = sorted(os.path.relpath(p, out).replace("\\", "/") for p in order)
    want = sorted([f"d455/{i}.npz" for i in range(3)] + [f"camera/{i}.npz" for i in range(3)]
                  + [f"lidar/lms111/{i}.npz" for i in range(5)] + [f"lidar/ugv_3d/{i}.npz" for i in range(2)]
                  + ["map.npz", "readouts.npz", "out.json"])
    assert names == want and os.path.basename(order[-1]) == "out.json"
    assert rec["counts"] == {"d455": 3, "sweeps": {"lms111": 5, "ugv_3d": 2}, "camera": 3, "exposure": 0}
    saved = P.decode_json(P.read_bytes(os.path.join(out, "out.json")), "out.json")
    assert saved["seeds"]["d455"] == {"root": "d455", "seed": [S.jsnum.seed_for(SEED, "d455")], "second": "index"}
    assert saved["seeds"]["lidar_lms111"]["seed"] == [S.jsnum.seed_for(SEED, "lidar_lms111")]
    assert set(saved["code"]) == set(S.CODE_FILES) and saved["code_changed"] == []
    assert saved["run_json_sha256"] == P.sha256(P.read_bytes(os.path.join(folder, "run.json")))
    with pytest.raises(SystemExit, match="rename"):
        run_flat(folder)
    static = write_run(mode="static")                                   # camera and D455 only
    run_flat(static)
    assert sorted(os.listdir(os.path.join(static, "out"))) == ["camera", "d455", "out.json", "readouts.npz"]


def test_refuses_runs_of_other_tour_files(isx, tmp_path, monkeypatch):
    """A run's outputs come only from the tour files it was made from: run.json's 'trajectory' must name the present
    files' sha256 when run() reads the tour itself, and out.json records them (the final review of M4)."""
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    stem = os.path.join(m4_paths.m4_folder("trajectories"), TOUR)
    os.makedirs(os.path.dirname(stem))
    P.write_new(stem + ".json", b"{}")
    P.write_new(stem + ".npz", b"npz")
    present = {".json": P.sha256(b"{}"), ".npz": P.sha256(b"npz")}
    other = write_run(extra={"trajectory": {".json": "0" * 64, ".npz": present[".npz"]}})
    with pytest.raises(ValueError, match="other tour files"):
        S.run(other, draw=DRAW, ids=IDS, pose_at=pose_at)
    unnamed = write_run(mode="static")
    with pytest.raises(ValueError, match="names no tour files"):
        S.run(unnamed, draw=DRAW, ids=IDS, pose_at=pose_at)
    assert not os.path.lexists(os.path.join(other, "out")) and not os.path.lexists(os.path.join(unnamed, "out"))
    good = write_run(mode="repeat", extra={"trajectory": present})
    monkeypatch.setattr(S.traj_read, "read", lambda tour: content())
    assert S.run(good, draw=DRAW, ids=IDS, pose_at=pose_at)["trajectory"] == present
    assert run_flat(write_run(mode="hold"))["trajectory"] is None


def test_noise_uses_seeds(isx, tmp_path, monkeypatch):
    """Two calls on the same inputs give equal files (out.json apart from its seconds), and the noise is the seeded
    streams' noise: the D455's depth_cam.rng(seed, index) and each LiDAR sweep's lidar_model.noise_rng(seed, name,
    index)."""
    a = write_run()
    run_flat(a)
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx2"))
    b = write_run()
    run_flat(b)
    for root, _, names in os.walk(os.path.join(a, "out")):
        for name in names:
            path = os.path.join(root, name)
            twin = os.path.join(b, "out", os.path.relpath(path, os.path.join(a, "out")))
            left, right = P.read_bytes(path), P.read_bytes(twin)
            if name == "out.json":
                left, right = (dict(P.decode_json(x, name), seconds=None, run=None) for x in (left, right))
            assert left == right, path
    raw = P.load_npz(os.path.join(a, "d455", "1.npz"))["depth"]
    want = depth_cam.apply(raw, profiles.SENSORS["d455"], depth_cam.rng(SEED, 1))
    np.testing.assert_array_equal(P.load_npz(os.path.join(a, "out", "d455", "1.npz"))["depth"], want)
    stored = P.load_npz(os.path.join(a, "lidar", "lms111", "3.npz"))
    noisy = lidar_model.add_noise(stored, lidar_model.load("lms111"), lidar_model.noise_rng(SEED, "lms111", 3))
    got = P.load_npz(os.path.join(a, "out", "lidar", "lms111", "3.npz"))
    for key in lidar_model.RETURN_ARRAYS:
        np.testing.assert_array_equal(got[key], noisy[key])
    np.testing.assert_array_equal(got["dropped"], stored["hit"] & ~noisy["hit"])


def test_exposure_pairs_passes(isx):
    """A colour run pairs with the flat run of its variant and tour whose camera samples are equal (moving, repeat and
    static with their own mode, else hold); a colour frame without its flat frame, or with another pose, is refused."""
    with pytest.raises(ValueError, match="no flat run"):
        S.partner(VARIANT, TOUR, "moving")
    hold = write_run(mode="hold")
    assert S.partner(VARIANT, TOUR, "static") == hold                    # no flat-static: the hold run
    static = write_run(mode="static")
    assert S.partner(VARIANT, TOUR, "static") == static
    moving = write_run(mode="moving")
    assert S.partner(VARIANT, TOUR, "moving") == moving
    assert S.partner(VARIANT, TOUR, "hold") == hold
    colour = write_run(pass_="colour", mode="moving")
    rec = S.run(colour, content=content())
    assert rec["partner"] == S.run_name(moving) and rec["counts"]["exposure"] == 3
    exp = P.decode_json(P.read_bytes(os.path.join(colour, "out", "exposure.json")), "exposure.json")
    frames = exp["frames"]
    assert [f["index"] for f in frames] == [0, 1, 2] and [f["t"] for f in frames] == [0.0, 0.2, 0.4]
    assert frames[0]["scale"] == frames[0]["metered_scale"]               # smoothing starts at the metered value
    assert frames[1]["metered_scale"] < frames[0]["metered_scale"]        # a brighter frame meters a smaller scale
    assert frames[0]["metered_scale"] > frames[1]["scale"] > frames[1]["metered_scale"]
    for f in frames:
        assert set(f) >= {"t_s", "iso", "f_number", "ev100", "png_sha256", "hdr_sha256", "flat_labels_sha256"}
        png = P.read_bytes(os.path.join(colour, "out", "exposure", f"{f['index']}.png"))
        assert P.sha256(png) == f["png_sha256"]
    lacking = write_run(pass_="colour", mode="repeat")         # no flat-repeat, and the hold run loses its frame 2
    os.rename(os.path.join(hold, "camera", "2"), os.path.join(hold, "camera", "2.x"))
    with pytest.raises(ValueError, match="no flat frame"):
        S.run(lacking, content=content())
    os.rename(os.path.join(hold, "camera", "2.x"), os.path.join(hold, "camera", "2"))
    shifted = write_run(pass_="colour", mode="static", pose_shift=0.5)
    with pytest.raises(ValueError, match="other camera sample"):
        S.run(shifted, content=content())


def test_lidar_frames_by_tick():
    """The render frame of a return is the frame that holds the middle of its tick: whole ticks per frame for the
    VLP-16 and the LMS111, 204.8 ticks per frame for the OS0-32 (cuts after ticks 204, 409, 613 and 818)."""
    def frames(name, step, sweep=0):
        prof = lidar_model.load(name)
        table = lidar_model.beam_table(prof)
        col = np.arange(len(table["azimuths_deg"]), dtype=np.int32)
        return S.lidar_frames({"column": col}, prof, sweep, step), lidar_model.tick_of_column(prof, col)

    f, tick = frames("vlp16", 50, sweep=2)
    assert f.min() == 10 and f.max() == 14 and np.all(f == 10 + tick // 360)
    assert f[1350] == 11 and f[450] == 13           # clockwise: the left (+90 deg) fires before the right (-90 deg)
    f, tick = frames("lms111", 50, sweep=3)                                # the sector's ticks 180 to 1260
    assert np.all(f == 6 + (tick >= 720)) and f[540] == 7                  # tick 720, on the boundary, starts frame 7
    f, tick = frames("os0_32", 50)
    cuts = [int(np.max(tick[f == k])) for k in range(5)]
    assert cuts == [204, 409, 613, 818, 1023]
    f, tick = frames("ugv_2d", 60)                                         # 15 Hz at 1/60 s: 360 ticks per frame
    assert np.all(f == tick // 360)


def test_lidar_placement_by_decision(isx):
    """frame_pose and held_pose place each return with the frames.npz pose of the frame that fired its tick;
    per_return_pose uses lidar_model.per_return_pose on the tour's sweep rows; a run without frames gets no LiDAR
    output."""
    folder = write_run()
    run_flat(folder)
    stored = P.load_npz(os.path.join(folder, "lidar", "lms111", "3.npz"))
    got = P.load_npz(os.path.join(folder, "out", "lidar", "lms111", "3.npz"))
    want_frame = 6 + ((stored["column"] + 180) >= 720)
    np.testing.assert_array_equal(got["frame"], want_frame)
    hit = got["hit"]
    shift = np.column_stack([0.1 * want_frame, np.zeros(len(hit)), np.full(len(hit), 0.25)])
    np.testing.assert_allclose(got["points_scene"][hit], got["points"][hit].astype(np.float64) + shift[hit], atol=1e-12)
    assert np.all(np.isnan(got["points_scene"][~hit]))
    hold = write_run(mode="hold", placement="held_pose")
    run_flat(hold)
    got = P.load_npz(os.path.join(hold, "out", "lidar", "ugv_3d", "1.npz"))
    assert np.all(got["frame"][got["hit"]] // 5 == 1)
    np.testing.assert_allclose(got["points_scene"][got["hit"]][:, 0] - got["points"][got["hit"]][:, 0], 0.5,
                               atol=1e-6)                                  # sweep 1 held at frame 5's pose
    per = write_run(mode="repeat", placement="per_return_pose")
    run_flat(per)
    got = P.load_npz(os.path.join(per, "out", "lidar", "lms111", "2.npz"))
    sweep = S.traj_read.sweep_poses(content(), "lms111")[2]
    noisy = {k: got[k] for k in lidar_model.RETURN_ARRAYS}
    np.testing.assert_array_equal(got["points_scene"], lidar_model.per_return_pose(noisy, sweep)["points_scene"])
    assert np.all(got["frame"] == -1)
    with pytest.raises(ValueError, match="placement"):
        S.place_sweep(noisy, lidar_model.load("lms111"), 2, "bvh", STEP, None, sweep)


def test_readouts_and_map(isx):
    """The crosshair of every flat camera frame (readouts.crosshair on the decoded labels and the flat depth), and per
    sweep the return count, the 3D LiDAR's point map size and the nearest obstacle; map.npz holds the final map."""
    folder = write_run()
    run_flat(folder)
    r = P.load_npz(os.path.join(folder, "out", "readouts.npz"))
    assert r["camera_index"].tolist() == [0, 1, 2]
    assert r["camera_element"].tolist() == [5, 5, 5] and r["camera_role"].tolist() == ["wall"] * 3
    assert r["camera_distance_m"].tolist() == [3.0] * 3 and r["camera_cls"].tolist() == [4] * 3
    pmap = pointmap.PointMap()
    sizes = []
    for i in range(2):
        got = P.load_npz(os.path.join(folder, "out", "lidar", "ugv_3d", f"{i}.npz"))
        pose = {"x": 0.2 * i, "y": 0.0, "yaw": 0.0}
        sizes.append(readouts.per_sweep(got, pose, 0.0, pmap, {"radius": 0.3})["map_size"])
    assert r["ugv_3d_map_size"].tolist() == sizes and r["lms111_map_size"].tolist() == [-1] * 5
    assert r["lms111_returns"].tolist() == [int(P.load_npz(os.path.join(folder, "out", "lidar", "lms111",
                                                                        f"{i}.npz"))["hit"].sum()) for i in range(5)]
    m = P.load_npz(os.path.join(folder, "out", "map.npz"))
    np.testing.assert_array_equal(m["points"], pmap.to_arrays()["points"])
    np.testing.assert_array_equal(m["ids"], pmap.to_arrays()["ids"])


def test_run_names():
    folder = m4_paths.m4_folder("tour_runs", "carryover", "drone_browser", "colour-static")
    assert S.run_of(folder) == {"variant": "carryover", "tour": "drone_browser", "pass": "colour", "mode": "static"}
    assert S.run_name(folder) == "carryover/drone_browser/colour-static"
    tie = m4_paths.m4_folder("tour_runs", "carryover", "drone_browser", "tie-hold")
    assert S.run_of(tie) == {"variant": "carryover", "tour": "drone_browser", "pass": "tie", "mode": "hold"}
    with pytest.raises(ValueError):
        S.run_of(os.path.join(m4_paths.m4_folder("tour_runs"), "full", "x", "flat-repeat.20261211-0912"))


def test_sensor_out_imports():
    assert loaded_on_import("sensor_out", ["isaacsim", "omni", "carb", "pxr"]) == []
    assert set(S.CODE_FILES) == import_closure("sensor_out.py")


# ------------------------------------------------------------------------------- the tie rule (M4 addendum, 12 Dec 2026)

def test_flat_outputs_take_labels_by_the_tie_rule(isx):
    """A flat run's outputs take the labels on coplanar faces from its tie run (tie_rule): the camera's (out/camera),
    the D455's and the LiDARs' labels, the read-outs and the map; depth and ranges stay the flat run's, and out.json
    names the tie run with its run.json's sha256 and the counts of relabelled pixels and returns."""
    folder = write_run(relabel=True)
    tie = S.tie_partner(VARIANT, TOUR, "moving")
    assert tie == m4_paths.m4_folder("tour_runs", VARIANT, TOUR, "tie-moving")
    run_flat(folder)
    out = os.path.join(folder, "out")
    slab, wall, sky = labels.CODE["slab"], labels.CODE["wall"], labels.SKY
    for i in range(3):
        cam = P.load_npz(os.path.join(out, "camera", f"{i}.npz"))
        assert set(cam) == {"cls", "inst", "relabelled"}
        assert (cam["cls"].dtype, cam["inst"].dtype, cam["relabelled"].dtype) == (np.uint8, np.uint16, bool)
        assert cam["cls"][4].tolist() == [slab] * W and cam["inst"][4].tolist() == [3] * W   # coplanar: the slab
        assert cam["cls"][5].tolist() == [wall] * W and cam["inst"][5].tolist() == [6] * W   # 5 cm apart: the wall
        assert cam["cls"][:4].tolist() == [[sky] * W] * 4 and cam["inst"][:4].tolist() == [[0] * W] * 4
        assert int(cam["relabelled"].sum()) == W and cam["relabelled"][4].all()
    r = P.load_npz(os.path.join(out, "readouts.npz"))
    assert r["camera_element"].tolist() == [2, 2, 2] and r["camera_cls"].tolist() == [slab] * 3
    assert r["camera_role"].tolist() == ["slab"] * 3 and r["camera_distance_m"].tolist() == [3.0] * 3
    d = P.load_npz(os.path.join(out, "d455", "0.npz"))
    assert set(d) == {"depth", "cls", "inst", "relabelled"}
    assert d["cls"][1].tolist() == [slab] * 10 and d["cls"][2].tolist() == [wall] * 10
    assert d["inst"][1].tolist() == [3] * 10 and int(d["relabelled"].sum()) == 10
    raw = P.load_npz(os.path.join(folder, "d455", "0.npz"))["depth"]
    np.testing.assert_array_equal(d["depth"], depth_cam.apply(raw, profiles.SENSORS["d455"], depth_cam.rng(SEED, 0)))
    relabelled = {}
    for name, count in (("lms111", 5), ("ugv_3d", 2)):
        relabelled[name] = 0
        for i in range(count):
            stored = P.load_npz(os.path.join(folder, "lidar", name, f"{i}.npz"))
            got = P.load_npz(os.path.join(out, "lidar", name, f"{i}.npz"))
            hit, idx = stored["hit"], np.arange(len(stored["hit"]))
            coplanar = hit & (idx % 3 == 0)
            assert got["relabelled"].tolist() == coplanar.tolist()
            assert np.all(got["element"][coplanar] == 2) and np.all(got["cls"][coplanar] == slab)
            assert np.all(got["element"][hit & ~coplanar] == 5) and np.all(got["cls"][hit & ~coplanar] == wall)
            noisy = lidar_model.add_noise(stored, lidar_model.load(name), lidar_model.noise_rng(SEED, name, i))
            np.testing.assert_array_equal(got["ranges"], noisy["ranges"])     # the flat ranges, the same noise
            relabelled[name] += int(coplanar.sum())
    assert 2 in P.load_npz(os.path.join(out, "map.npz"))["ids"].tolist()
    saved = P.decode_json(P.read_bytes(os.path.join(out, "out.json")), "out.json")
    assert saved["tie"] == {"run": f"{VARIANT}/{TOUR}/tie-moving",
                            "run_json_sha256": P.sha256(P.read_bytes(os.path.join(tie, "run.json")))}
    assert saved["relabelled"] == {"camera_pixels": 3 * W, "d455_pixels": 3 * 10, "lidar_returns": relabelled}


def test_equal_tie_run_changes_no_label(isx):
    """A tie run that shows what the flat run shows changes no label: the outputs' labels are the flat run's."""
    folder = write_run()
    run_flat(folder)
    out = os.path.join(folder, "out")
    cam = P.load_npz(os.path.join(out, "camera", "0.npz"))
    assert not cam["relabelled"].any() and cam["cls"][4:].tolist() == [[labels.CODE["wall"]] * W] * 4
    got = P.load_npz(os.path.join(out, "lidar", "lms111", "0.npz"))
    stored = P.load_npz(os.path.join(folder, "lidar", "lms111", "0.npz"))
    assert not got["relabelled"].any() and got["element"].tolist() == stored["element"].tolist()
    saved = P.decode_json(P.read_bytes(os.path.join(out, "out.json")), "out.json")
    assert saved["relabelled"] == {"camera_pixels": 0, "d455_pixels": 0, "lidar_returns": {"lms111": 0, "ugv_3d": 0}}


def test_flat_run_needs_its_tie_run(isx):
    """A flat run without its tie run (tie-<mode> of its variant and tour) gets no outputs."""
    folder = write_run(tie=False)
    with pytest.raises(ValueError, match="no tie run"):
        S.tie_partner(VARIANT, TOUR, "moving")
    with pytest.raises(ValueError, match="no tie run"):
        run_flat(folder)
    assert not os.path.lexists(os.path.join(folder, "out"))


def test_refuses_tie_runs_that_do_not_pair(isx, tmp_path, monkeypatch):
    """A tie run whose camera samples, D455 frames, counts or beams differ from its flat run's is refused before any
    output is written."""
    flat = write_run(tie=False)
    write_run("tie", pose_shift=0.5)
    with pytest.raises(ValueError, match="other camera sample"):
        run_flat(flat)
    assert not os.path.lexists(os.path.join(flat, "out"))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx2"))
    flat = write_run(tie=False)
    write_run("tie", n=2)
    with pytest.raises(ValueError, match="samples"):
        run_flat(flat)
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx3"))
    flat = write_run()
    tie = S.tie_partner(VARIANT, TOUR, "moving")
    path = os.path.join(tie, "lidar", "lms111", "2.npz")
    arrays = dict(P.load_npz(path))
    arrays["column"] = arrays["column"][::-1].copy()
    os.remove(path)
    P.write_new(path, P.npz_bytes(**arrays))
    with pytest.raises(ValueError, match="beams"):
        run_flat(flat)
    assert not os.path.lexists(os.path.join(flat, "out"))


def test_refuses_tie_runs_of_other_d455_samples_or_records(isx, tmp_path, monkeypatch):
    """A tie run whose D455 frame alone shows another pose, or whose run.json differs from the flat run's in a field
    that pairs them (the placement here), is refused before any output is written."""
    flat = write_run(tie=False)
    tie = write_run("tie")
    path = os.path.join(tie, "d455", "1.json")
    rec = P.decode_json(P.read_bytes(path), "1.json")
    os.remove(path)
    P.write_new(path, P.json_bytes(dict(rec, pose=cam_pose(9))))
    with pytest.raises(ValueError, match="D455 frame 1"):
        run_flat(flat)
    assert not os.path.lexists(os.path.join(flat, "out"))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx2"))
    flat = write_run(tie=False)
    write_run("tie", extra={"placement": "held_pose"})
    with pytest.raises(ValueError, match="placement"):
        run_flat(flat)
    assert not os.path.lexists(os.path.join(flat, "out"))


def test_tie_frames_decode_through_their_own_maps(isx, tmp_path, monkeypatch):
    """Each flat and tie frame is decoded through its own labels.json (pre-flight M30): a tie run whose camera and D455
    frames number their ids otherwise gives the same outputs, byte for byte."""
    a = write_run(relabel=True)
    run_flat(a)
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx2"))
    b = write_run(relabel=True, renumber=True)
    run_flat(b)
    names = [f"camera/{i}.npz" for i in range(3)] + [f"d455/{i}.npz" for i in range(3)] + ["readouts.npz", "map.npz"]
    for rel in names:
        assert P.read_bytes(os.path.join(a, "out", rel)) == P.read_bytes(os.path.join(b, "out", rel)), rel
    assert P.load_npz(os.path.join(b, "out", "camera", "0.npz"))["relabelled"].sum() == W


def test_tie_run_has_no_outputs(isx):
    """A tie run's labels go into its flat run's outputs; the tie run itself gets none."""
    write_run()
    tie = S.tie_partner(VARIANT, TOUR, "moving")
    with pytest.raises(ValueError, match="no outputs of its own"):
        run_flat(tie)
    assert not os.path.lexists(os.path.join(tie, "out"))
