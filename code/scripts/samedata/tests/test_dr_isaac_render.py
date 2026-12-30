"""Tests of dr_isaac_render.py (plan docs/superpowers/plans/2026-12-21-drone-isaac-test.md, Task 4: view tours and
the render plan; Task 5: crops and labels).

The storey is the first of select_storeys (c029_d03, storey 4), read from the base scene package and the base dataset
gercekci-v2 (through frame_ref only). The episodes are built by hand in run_episode's form. Every file goes under
pytest's tmp_path: paths.OUT_DIR (the M4 trajectories folder), plan.PLANS_DIR, paths.ISX_OUT (a fake M5 build
record and, for Task 5, synthetic encoded frames: arrays made here, never a render) and dr_isaac_render.OUT_DIR (crops
and labels) are pointed there. Nothing is rendered, no real image is opened and no model is loaded (Task 5's label
test uses a stand-in predictor).
"""
import functools
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_isaac as I  # noqa: E402
import dr_isaac_render as R  # noqa: E402
import dr_world as W  # noqa: E402
import plan as P  # noqa: E402

import croprule  # noqa: E402  (scripts/cmp728, on sys.path through dr_isaac)
import m4_paths  # noqa: E402
import m5_paths  # noqa: E402
import traj_read  # noqa: E402
import trajectory  # noqa: E402

FIRST = ("c029_d03", 4)                       # select_storeys(40, 0)[0], a formwork_deck storey-draw


@functools.lru_cache(maxsize=1)
def _storey():
    return I.load_storey(*FIRST)


def _centre(s, k):
    return W.column_centre(s.storey.columns[k])


def _episode(s) -> dict:
    """A hand-built episode in run_episode's form (a JSON round trip, as Task 3 writes it): four views of three
    columns, one column seen twice and two views from one pose (the same step), one view from due east."""
    picks = [(0, 0.0, 2.0, 5), (10, 135.0, 1.5, 9), (20, -90.0, 3.0, 14), (0, 60.0, 2.5, 30)]
    views = []
    for k, ang, dist, step in picks:
        c = _centre(s, k)
        a = math.radians(ang)
        views.append({"column": s.storey.column_ids[k], "x": float(c[0] + dist * math.cos(a)),
                      "y": float(c[1] + dist * math.sin(a)), "step": step})
    c30 = _centre(s, 30)
    views.insert(3, {"column": s.storey.column_ids[30], "x": views[2]["x"], "y": views[2]["y"], "step": 14})
    assert math.hypot(c30[0] - views[2]["x"], c30[1] - views[2]["y"]) > 0.3
    ep = {"policy": "greedy", "key": s.key, "draw": s.draw, "storey": s.storey_index, "level": "isaac",
          "fingerprint": W.storey_fingerprint(s.storey), "views": views,
          "path": [[float(s.storey.start[0]), float(s.storey.start[1])]]}
    return json.loads(json.dumps(ep))


def _use_tmp(monkeypatch, tmp_path, stages=True) -> str:
    """Point the outputs at tmp_path (OUT_DIR, PLANS_DIR, ISX_OUT); with stages, a fake M5 build record of the draw."""
    monkeypatch.setattr(R.paths, "OUT_DIR", str(tmp_path / "isaac"))
    monkeypatch.setattr(P, "PLANS_DIR", str(tmp_path / "plans"))
    isx = str(tmp_path / "isx").replace("\\", "/")
    monkeypatch.setattr(R.paths, "ISX_OUT", isx)
    if stages:
        d = os.path.join(isx, "m5", "stages", I.DATASET, FIRST[0])
        os.makedirs(d)
        open(os.path.join(d, "build.json"), "xb").close()
    return isx


def _files(root) -> list:
    return sorted(os.path.relpath(os.path.join(d, f), root).replace("\\", "/")
                  for d, _, fs in os.walk(root) for f in fs)


def _ang(a, b) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


# ------------------------------------------------------------------------------------------------ view poses
def test_view_poses_face_the_column():
    s = _storey()
    ep = _episode(s)
    poses = R.view_poses(ep, s)
    assert len(poses) == len(ep["views"]) == 5
    cam = croprule.Camera()
    for p, v in zip(poses, ep["views"]):
        assert p["column"] == v["column"] and p["step"] == v["step"]
        assert (p["x"], p["y"]) == (v["x"], v["y"])
        assert p["h"] == R.CAM_H_M == 1.45 and abs(p["z"] - (s.floor_top + 1.45)) < 1e-12
        assert p["pitch_deg"] == 0.0 and p["roll_deg"] == 0.0 and -180.0 <= p["yaw_deg"] < 180.0
        c = _centre(s, s.storey.column_ids.index(v["column"]))
        u = (c - np.array([p["x"], p["y"]])) / np.hypot(*(c - np.array([p["x"], p["y"]])))
        rot = croprule.cam_matrix(math.radians(p["yaw_deg"]), math.radians(p["pitch_deg"]),
                                  math.radians(p["roll_deg"]))
        assert np.allclose(rot[2], [u[0], u[1], 0.0], atol=1e-9)        # the camera looks at the column centre
        pc = rot @ (np.array([c[0], c[1], p["z"]]) - np.array([p["x"], p["y"], p["z"]]))
        assert pc[2] > 0.9 and abs(cam.fx * pc[0] / pc[2]) < 1e-6         # on the image's middle column
        assert abs(cam.fy * pc[1] / pc[2]) < 1e-6                         # and its middle row (pitch 0)
    assert poses[0]["yaw_deg"] == -180.0                                 # seen from due east: looks west
    assert abs(poses[1]["yaw_deg"] - (-45.0)) < 1e-9 and abs(poses[2]["yaw_deg"] - 90.0) < 1e-9
    other = dict(ep, key="c052_d02_s4", draw="c052_d02")
    with pytest.raises(ValueError, match="key"):
        R.view_poses(other, s)
    with pytest.raises(ValueError, match="fingerprint"):
        R.view_poses(dict(ep, fingerprint="0" * 16), s)
    bad = dict(ep, views=ep["views"][:1] + [dict(ep["views"][1], column="no-such-column")])
    with pytest.raises(ValueError, match="no-such-column"):
        R.view_poses(bad, s)
    assert R.view_poses(dict(ep, views=[]), s) == []


# ------------------------------------------------------------------------------------------------ view tours
def test_view_tour_samples_are_the_poses(monkeypatch, tmp_path):
    s = _storey()
    _use_tmp(monkeypatch, tmp_path, stages=False)
    poses = R.view_poses(_episode(s), s)
    assert R.write_view_tour("t4_views_a", poses, s.draw, s.storey_index) == "t4_views_a"
    folder = m4_paths.m4_folder("trajectories")
    assert os.path.normcase(folder).startswith(os.path.normcase(str(tmp_path)))
    assert _files(tmp_path) == ["isaac/m4/trajectories/t4_views_a.json", "isaac/m4/trajectories/t4_views_a.npz"]
    content = traj_read.read("t4_views_a")
    samples = traj_read.camera_samples(content)
    assert len(samples) == len(poses)
    for smp, p in zip(samples, poses):
        q = smp["pose"]
        assert max(abs(q[k] - p[k]) for k in ("x", "y", "z", "h")) <= 1e-3
        assert max(_ang(q[k], p[k]) for k in ("yaw_deg", "pitch_deg", "roll_deg")) <= 0.1
    meta = content["meta"]
    assert meta["format"] == traj_read.FORMAT and meta["vehicle"] == "robot" and meta["kind"] == R.VIEW_KIND
    assert (meta["dataset"], meta["draw"], meta["storey"]) == (I.DATASET, s.draw, s.storey_index)
    assert meta["scene_draw"] == I.draw_records()[s.draw]
    assert [g["id"] for g in meta["goals"]] == [p["column"] for p in poses]
    assert [g["step"] for g in meta["goals"]] == [p["step"] for p in poses]
    times = [smp["t"] for smp in samples]
    assert all(b > a for a, b in zip(times, times[1:]))
    assert [g["arrival_t"] for g in meta["goals"]] == times
    assert trajectory.camera_times(times, meta["duration_s"], meta["sampling"]["camera_hz"]) == times
    before = {f: open(os.path.join(folder, f), "rb").read() for f in os.listdir(folder)}
    with pytest.raises(FileExistsError):
        R.write_view_tour("t4_views_a", poses, s.draw, s.storey_index)
    assert {f: open(os.path.join(folder, f), "rb").read() for f in os.listdir(folder)} == before
    R.write_view_tour("t4_views_b", poses, s.draw, s.storey_index)
    with open(os.path.join(folder, "t4_views_b.npz"), "rb") as f:
        assert f.read() == before["t4_views_a.npz"]                     # the same poses give the same bytes
    with open(os.path.join(folder, "t4_views_b.json"), "rb") as f:
        data = f.read()
    assert b"\r" not in data and data.endswith(b"\n")
    with pytest.raises(ValueError, match="storey"):
        R.write_view_tour("t4_views_c", poses, s.draw, 3)                # z - h is storey 4's floor, not 3's
    with pytest.raises(ValueError, match="pose"):
        R.write_view_tour("t4_views_d", [], s.draw, s.storey_index)
    assert not [f for f in os.listdir(folder) if f.startswith(("t4_views_c", "t4_views_d"))]


def test_view_tour_samples_have_a_camera_storey(monkeypatch, tmp_path):
    import post_m5
    import render_list
    s = _storey()
    _use_tmp(monkeypatch, tmp_path)
    poses = R.view_poses(_episode(s), s)
    stem = R.write_view_tour("t4_views", poses, s.draw, s.storey_index)
    path = R.build_render_plan("t4plan", [stem])
    assert os.path.normcase(path) == os.path.normcase(os.path.join(str(tmp_path / "plans"), "t4plan.json"))
    plan = P.read_plan("t4plan")
    frames = plan["frames"]
    assert [f["key"] for f in frames] == [f"{stem}-{i:04d}" for i in range(len(poses))]
    assert [d["key"] for d in plan["draws"]] == [s.draw]
    for f, p in zip(frames, poses):
        assert f["source"] == "tour" and f["kind"] == "robot"            # the tour kind that keeps h (Task 0)
        assert f["camera_storey"] == s.storey_index and f["pose"]["h"] == 1.45
        assert f["pose"] == {k: p[k] for k in P.POSE_KEYS}
    tops = P.floor_tops()
    assert P.camera_storey(dict(frames[0]["pose"], h=None), tops) is None    # a drone pose would have none
    job = render_list._head("t4plan", ("varied",))[1]                   # render_list's checks that need no pxr
    samples = traj_read.camera_samples(traj_read.read(stem))
    assert [fr["t"] for d in job["draws"] for fr in d["frames"]] == [smp["t"] for smp in samples]
    tours = post_m5.tour_times(frames)                                  # post_m5 accepts the samples
    assert sorted(tours) == [f["key"] for f in frames]
    assert {v["camera_hz"] for v in tours.values()} == {R.CAMERA_HZ}
    two = P.read_plan(os.path.basename(R.build_render_plan("t4two", [(stem, [0, 1])]))[:-5])
    assert [f["key"] for f in two["frames"]] == [f"{stem}-0000", f"{stem}-0001"]
    with pytest.raises(FileExistsError):
        R.build_render_plan("t4plan", [stem])
    monkeypatch.setattr(R.paths, "ISX_OUT", str(tmp_path / "isx_empty").replace("\\", "/"))
    with pytest.raises(ValueError, match=s.draw):
        R.build_render_plan("t4none", [stem])                           # no M5 stages: refused, nothing written
    assert sorted(os.listdir(tmp_path / "plans")) == ["t4plan.json", "t4plan.json.sha256", "t4two.json",
                                                      "t4two.json.sha256"]


# ------------------------------------------------------------------------------------------------ Task 5: crops
PROP_VALUE = 935 + 3                          # a page prop's instance value (encode.encode_instance: 935 + i)


def _jpeg(img) -> bytes:
    import cv2
    return cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tobytes()


def _read(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _sides(s, k) -> tuple:
    K = np.asarray(s.storey.meta["bim_columns"][k], float)
    return float(np.hypot(*(K[1] - K[0]))), float(np.hypot(*(K[3] - K[0])))


def _face_on(s, k, dist) -> tuple:
    """(x, y, b): a pose dist from column k's BIM centre on the normal of a long face, and the half thickness b; the
    camera turned to the centre looks straight at that face, which lies dist - b in front of it."""
    K = np.asarray(s.storey.meta["bim_columns"][k], float)
    e0, e1 = K[1] - K[0], K[3] - K[0]
    short = e1 if np.hypot(*e1) <= np.hypot(*e0) else e0
    n = short / np.hypot(*short)
    c = K.mean(0)
    return float(c[0] + dist * n[0]), float(c[1] + dist * n[1]), float(np.hypot(*short) / 2.0)


def _views_episode(s, views) -> dict:
    """An episode in run_episode's form (after a JSON round trip) whose views are [(column index, x, y, step)]."""
    ep = {"policy": "greedy", "key": s.key, "draw": s.draw, "storey": s.storey_index, "level": "isaac",
          "fingerprint": W.storey_fingerprint(s.storey),
          "views": [{"column": s.storey.column_ids[k], "x": x, "y": y, "step": st} for k, x, y, st in views],
          "path": [[float(s.storey.start[0]), float(s.storey.start[1])]]}
    return json.loads(json.dumps(ep))


def _rgb() -> np.ndarray:
    """A synthetic BGR frame of 1080 x 1920 (a pattern, not a render)."""
    v, u = np.indices((1080, 1920))
    return np.stack([(u * 7 + v * 3) % 256, (u * 2 + v * 5) % 256, (u + v) % 256], -1).astype(np.uint8)


def _write_encoded(plan_name, sha, frame, rgb, inst, depth_mm, with_rgb=True) -> str:
    """A synthetic finished frame of the varied set in m5_folder("encoded", plan, "varied", key): rgb.jpg (hlg_cut's
    file; here a pattern at q95), inst.png and depth.png (encode.png_bytes) and meta.json last, naming the plan's
    sha256, the set, the key, the pose and the label files' sha256 as post_m5 writes them."""
    import hashlib
    import encode
    import post_m5
    folder = m5_paths.m5_folder("encoded", plan_name, "varied", frame["key"])
    os.makedirs(folder, exist_ok=True)
    files = {"inst.png": encode.png_bytes(inst), "depth.png": encode.png_bytes(depth_mm)}
    if with_rgb:
        files["rgb.jpg"] = _jpeg(rgb)
    for name, data in files.items():
        with open(os.path.join(folder, name), "xb") as f:
            f.write(data)
    meta = {"format": post_m5.FORMAT, "plan": plan_name, "plan_sha256": sha, "key": frame["key"], "set": "varied",
            "variant": "site", "source": frame["source"], "kind": frame["kind"],
            "camera_storey": frame["camera_storey"], "pose": frame["pose"],
            "files": {n: hashlib.sha256(d).hexdigest() for n, d in files.items() if n != "rgb.jpg"}}
    with open(os.path.join(folder, "meta.json"), "xb") as f:
        f.write(m5_paths.record_bytes(meta))
    return folder


def test_visible_share_from_instance_mask():
    import datagen_post
    assert R.MIN_SHARE == datagen_post.MIN_SHARE == 0.5 and R.OCC_MARGIN_M == 0.01     # the training crop rule
    eid, slab, other = 611, 127, 700
    inst = np.zeros((30, 40), np.uint16)
    depth = np.full((30, 40), 5.0)
    prism = np.zeros((30, 40))
    prism[5:25, 10:30] = 3.0                                  # the column's prism alone: 20 x 20 px at 3 m
    inst[5:25, 8:32] = eid + 1                                # its instance (its formwork reaches past the prism)
    win = [5, -10, 35, 20]                                    # leaves the frame at the top; prism rows 20-24 below it
    assert R.visible_share(inst, depth, prism, eid, win, ignore=(slab,)) == {"solo": 300, "visible": 300,
                                                                              "share": 1.0}
    inst[5:8, 10:30], depth[5:8, 10:30] = other + 1, 1.0      # another instance nearer than the prism: 60 px hidden
    inst[8:10, 10:30], depth[8:10, 10:30] = slab + 1, 1.0     # a slab never hides (40 px)
    inst[10:11, 10:30] = 0                                    # nor does no instance (20 px)
    inst[11:12, 10:30], depth[11:12, 10:30] = other + 1, 2.995    # within the 0.01 m margin: not hidden (20 px)
    inst[12:13, 10:30], depth[12:13, 10:30] = other + 1, 2.98     # beyond it: hidden (20 px)
    inst[22:25, 10:30], depth[22:25, 10:30] = other + 1, 1.0  # outside the window: not counted
    assert R.visible_share(inst, depth, prism, eid, win, ignore=(slab,)) == {"solo": 300, "visible": 220,
                                                                              "share": 220 / 300}
    assert R.visible_share(inst, depth, prism, eid, win)["visible"] == 180                # unless no slab is given
    # where every other value is a nearer instance, the share is that of the window's prism pixels with value id + 1
    inst2 = np.where(prism > 0, np.where(np.arange(40)[None, :] % 3 == 0, other + 1, eid + 1), 0).astype(np.uint16)
    depth2 = np.where(inst2 == other + 1, 1.0, 3.0)
    on = (prism > 0)[0:20, 5:35]
    want = float((inst2[0:20, 5:35][on] == eid + 1).mean())
    assert want == 0.7 and R.visible_share(inst2, depth2, prism, eid, win)["share"] == want    # 14 of 20 columns
    # no prism pixel in the window: share 0, as the training rule gives
    assert R.visible_share(inst, depth, prism, eid, [50, 0, 80, 30]) == {"solo": 0, "visible": 0, "share": 0.0}
    assert R.visible_share(inst, depth, prism, eid, [0, 0, 10, 30])["solo"] == 0          # beside the prism


def test_window_clipped_near_column(monkeypatch, tmp_path):
    import cv2
    s = _storey()
    _use_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(R, "OUT_DIR", str(tmp_path / "drone"))
    k = next(i for i in range(len(s.storey.column_ids)) if 0.6 <= max(_sides(s, i)) <= 0.8)
    cid = s.storey.column_ids[k]
    x, y, b = _face_on(s, k, 1.2)                                       # 1.2 m from the centre (1.0-1.5 m)
    poses = R.view_poses(_views_episode(s, [(k, x, y, 3), (k, x, y, 4), (k, x, y, 5)]), s)
    pose = poses[0]
    prism = R.column_prism(s, cid)
    K = np.asarray(s.storey.meta["bim_columns"][k], float)
    assert np.allclose(prism["corners"], K) and prism["element_id"] == s.storey.meta["element_ids"][k]
    assert prism["z0"] == 0.0 and abs(prism["z1"] - (12.0 - 9.6)) < 1e-9                # the floor to the soffit
    # the window: croprule.window_of on silhouette_points from the pose (h 1.45 above the floor) and the BIM corners
    rot = croprule.cam_matrix(math.radians(pose["yaw_deg"]), 0.0, 0.0)
    L, Rr = croprule.silhouette_points(K, K.mean(0), np.array([x, y, 1.45]), rot, croprule.Camera())
    win = [int(v) for v in croprule.window_of(L, Rr)]
    g = R.view_window(prism, pose)
    assert g["window"] == win
    assert win[0] < 0 or win[1] < 0 or win[2] > 1920 or win[3] > 1080           # the window leaves the frame
    crop = [max(0, win[0]), max(0, win[1]), min(1920, win[2]), min(1080, win[3])]
    assert g["crop_window"] == crop and crop != win
    # the prism alone, against croprule's projection: the pixels whose centres lie between the silhouette edges, on
    # every row, all on the near long face, which faces the camera at depth 1.2 - b
    pd = R.prism_depth(prism, pose)
    lo, hi = sorted((float(L[0, 0]), float(Rr[0, 0])))
    cols = np.flatnonzero((pd > 0).any(0))
    assert cols.tolist() == [i for i in range(1920) if lo < i + 0.5 < hi]
    assert (pd[:, cols] > 0).all() and np.allclose(pd[pd > 0], 1.2 - b, atol=1e-9)
    # three frames of this view: a nearer prop over the top 0, 540 and 541 of the 1,080 rows
    stem = R.write_view_tour("t5_near", poses, s.draw, s.storey_index)
    R.build_render_plan("t5near", [stem])
    plan = P.read_plan("t5near")
    sha = P.sha256(P.plan_bytes(plan))
    frames, keys = plan["frames"], [f["key"] for f in plan["frames"]]
    with pytest.raises(ValueError, match=keys[0]):
        R.crop_views("t5near")                                          # no encoded frame yet: refused
    rgb, eid = _rgb(), prism["element_id"]
    for f, rows_hidden in zip(frames, (0, 540, 541)):
        inst = np.zeros((1080, 1920), np.uint16)
        inst[:, cols[0] - 25:cols[-1] + 26] = eid + 1                   # the column (formwork reaches past the prism)
        depth = np.full((1080, 1920), 1050, np.uint16)
        inst[:rows_hidden], depth[:rows_hidden] = PROP_VALUE, 500
        _write_encoded("t5near", sha, f, rgb, inst, depth, with_rgb=f is not frames[-1])
    with pytest.raises(ValueError, match=f"{keys[2]}.*rgb.jpg"):
        R.crop_views("t5near")                                          # no rgb.jpg (hlg_cut's) yet: refused
    assert not os.path.exists(R.crops_folder("t5near"))                 # nothing written before every frame is there
    with open(os.path.join(m5_paths.m5_folder("encoded", "t5near", "varied", keys[2]), "rgb.jpg"), "xb") as fh:
        fh.write(_jpeg(rgb))
    rows = R.crop_views("t5near")
    assert [r["code"] for r in rows] == keys and [r["column"] for r in rows] == [cid] * 3
    assert [r["visible_share"] for r in rows] == [1.0, 0.5, 539 / 1080]
    assert [r["counted"] for r in rows] == [True, True, False]           # counts only at visible share >= 0.5
    assert all(r["window"] == win and r["crop_window"] == crop for r in rows)
    decoded = cv2.imdecode(np.frombuffer(_jpeg(rgb), np.uint8), cv2.IMREAD_COLOR)
    want = _jpeg(decoded[crop[1]:crop[3], crop[0]:crop[2]])
    for r in rows[:2]:
        data = _read(r["path"])
        assert data == want                                             # the window clipped to the frame, JPEG q95
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (crop[3] - crop[1], crop[2] - crop[0], 3)
    assert rows[2]["path"] is None
    out = R.crops_folder("t5near")
    assert sorted(os.listdir(out)) == sorted([keys[0] + ".jpg", keys[1] + ".jpg", "views.json"])
    before = {n: _read(os.path.join(out, n)) for n in os.listdir(out)}
    assert b"\r" not in before["views.json"]
    assert R.crop_views("t5near") == rows                               # written once: read back, nothing new
    assert {n: _read(os.path.join(out, n)) for n in os.listdir(out)} == before


def test_label_fuses_the_counted_views_of_each_tour(monkeypatch, tmp_path):
    import arm5
    import dr_twin
    assert R.CLASS_OF_STATE == arm5.STATES and R.CLASSES == tuple(arm5.CLASSES) == dr_twin.CLASSES
    assert R.LABEL_SEEDS == dr_twin.SEEDS == (0, 1, 2)
    s = _storey()
    _use_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(R, "OUT_DIR", str(tmp_path / "drone"))
    k1, k2 = [i for i in range(len(s.storey.column_ids)) if max(_sides(s, i)) <= 1.0][:2]
    (x1, y1, _), (x2, y2, _) = _face_on(s, k1, 2.5), _face_on(s, k2, 2.5)
    ta = R.write_view_tour("t5_a", R.view_poses(_views_episode(s, [(k1, x1, y1, 2), (k1, x1, y1, 3),
                                                                   (k2, x2, y2, 7)]), s),
                           s.draw, s.storey_index, source={"episode": "greedy_c029_d03_s4.json"})
    tb = R.write_view_tour("t5_b", R.view_poses(_views_episode(s, [(k2, x2, y2, 4)]), s), s.draw, s.storey_index)
    R.build_render_plan("t5lab", [ta, tb])
    plan = P.read_plan("t5lab")
    sha = P.sha256(P.plan_bytes(plan))
    rgb = _rgb()
    for f in plan["frames"]:
        tour, idx = f["key"].rsplit("-", 1)
        pr = R.column_prism(s, traj_read.read(tour)["meta"]["goals"][int(idx)]["id"])
        pd = R.prism_depth(pr, f["pose"])
        inst = np.where(pd > 0, pr["element_id"] + 1, 0).astype(np.uint16)
        depth = np.where(pd > 0, np.round(pd * 1000.0), 4000).astype(np.uint16)
        if f["key"] == f"{ta}-0002":
            inst[:], depth[:] = PROP_VALUE, 300                         # hidden: not counted, never labelled
        _write_encoded("t5lab", sha, f, rgb, inst, depth)
    with pytest.raises(ValueError, match="cuda"):
        R.label("t5lab", device="cpu")                                  # the adapters need the GPU: nothing written
    assert not os.path.exists(R.crops_folder("t5lab")) and not os.path.exists(R.labels_path("t5lab"))
    calls, p_kal, p_dok = [], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1]

    def stand_in(seed, rows):
        calls.append((seed, [r["code"] for r in rows]))
        assert all(os.path.isfile(r["path"]) for r in rows)
        return {r["code"]: (p_dok if r["code"].startswith(tb) else p_kal) for r in rows}

    doc = R.label("t5lab", device="cpu", predict=stand_in)
    counted = [f"{ta}-0000", f"{ta}-0001", f"{tb}-0000"]
    assert calls == [(0, counted), (1, counted), (2, counted)]          # three seeds, counted views only
    assert doc["seeds"] == [0, 1, 2] and doc["plan"] == "t5lab" and doc["plan_sha256"] == sha
    c1, c2 = s.storey.column_ids[k1], s.storey.column_ids[k2]
    A, B = doc["tours"][ta], doc["tours"][tb]
    assert (A["draw"], A["storey"], A["source"]) == (s.draw, 4, {"episode": "greedy_c029_d03_s4.json"})
    assert A["columns"][c1] == {"truth": "kalipta", "views": 2, "fused": "kalipta", "single": "kalipta",
                                "per_view": {f"{ta}-0000": "kalipta", f"{ta}-0001": "kalipta"},
                                "fused_probs": p_kal}
    assert A["columns"][c2]["views"] == 0 and A["columns"][c2]["fused"] is None       # its one view did not count
    assert B["columns"][c2]["fused"] == "dokulmus" and B["columns"][c2]["truth"] == "kalipta"
    assert A["summary"]["columns_with_truth"] == 55 and A["summary"]["viewed_with_truth"] == 1
    assert A["summary"]["fused_correct"] == 1 and B["summary"]["fused_correct"] == 0
    assert doc["summary"]["viewed_with_truth"] == 2 and doc["summary"]["fused_correct"] == 1
    assert doc["summary"]["fused_accuracy_of_viewed"] == 0.5 and doc["summary"]["views_counted"] == 3
    data = _read(R.labels_path("t5lab"))
    assert b"\r" not in data and json.loads(data) == doc
    with pytest.raises(FileExistsError):
        R.label("t5lab", device="cpu", predict=stand_in)                # written once


# ------------------------------------------------------------------------------------------------ controller fix round
def _marked_names() -> list:
    """A plain name holding each refusal mark that a plain name can hold (paths._REFUSED and m5_paths.SAMEDATA_MARKS
    without their '/'), 'real' first, and 'labels' (m5_paths.SAMEDATA_FOLDERS)."""
    marks = [m.strip("/") for m in R.paths._REFUSED + m5_paths.SAMEDATA_MARKS]
    return ["v_real_x"] + [f"v_{m}_x" for m in marks if m != "real" and R.paths.is_plain(m)] + ["labels"]


def test_names_with_a_refusal_mark_are_refused_before_writing(monkeypatch, tmp_path):
    s = _storey()
    _use_tmp(monkeypatch, tmp_path)
    poses = R.view_poses(_episode(s), s)
    names = _marked_names()
    assert {"v_real_x", "v_q7_x", "v_sfm_x", "v_ros2_x", "v_replay_x", "v_kontrol_x", "labels"} <= set(names)
    start = _files(tmp_path)
    for name in names:
        with pytest.raises(ValueError, match="refusal mark"):
            R.write_view_tour(name, poses, s.draw, s.storey_index)        # a marked tour stem: nothing written
    assert _files(tmp_path) == start
    checked, real_check = [], m5_paths.check_name

    def spy(part):
        checked.append(part)
        return real_check(part)

    monkeypatch.setattr(m5_paths, "check_name", spy)
    stem = R.write_view_tour("t4_names", poses, s.draw, s.storey_index)
    assert {stem} | {f"{stem}-{i:04d}" for i in range(len(poses))} <= set(checked)   # the stem and its frame keys
    before = _files(tmp_path)
    for name in names:
        with pytest.raises(ValueError, match="refusal mark"):
            R.build_render_plan(name, [stem])                             # a marked plan name
        with pytest.raises(ValueError, match="refusal mark"):
            R.build_render_plan("t4names", [name])                        # a marked stem, refused before it is read
        with pytest.raises(ValueError, match="refusal mark"):
            R.build_render_plan("t4names", [stem, (name, [0])])
    assert _files(tmp_path) == before                                    # no plan written
    checked.clear()
    R.build_render_plan("t4names", [(stem, [1, 3])])
    assert {"t4names", stem, f"{stem}-0001", f"{stem}-0003"} <= set(checked)


def test_window_too_large_is_not_counted(monkeypatch, tmp_path):
    import datagen_post
    s = _storey()
    _use_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(R, "OUT_DIR", str(tmp_path / "drone"))
    k = next(i for i in range(len(s.storey.column_ids)) if 0.6 <= max(_sides(s, i)) <= 0.8)
    (xa, ya, _), (xb, yb, _) = _face_on(s, k, 0.3), _face_on(s, k, 0.4)
    poses = R.view_poses(_views_episode(s, [(k, xa, ya, 1), (k, xb, yb, 2)]), s)
    prism = R.column_prism(s, s.storey.column_ids[k])
    wins = [R.view_window(prism, p)["window"] for p in poses]
    frames = [(w[2] - w[0]) * (w[3] - w[1]) / (1920.0 * 1080.0) for w in wins]
    assert frames[0] > 64 > frames[1] > 32                              # 0.3 m: over the 64-frame limit; 0.4 m: under
    assert [datagen_post.window_too_large(w, 1920, 1080) for w in wins] == [True, False]
    stem = R.write_view_tour("t5_large", poses, s.draw, s.storey_index)
    R.build_render_plan("t5large", [stem])
    plan = P.read_plan("t5large")
    sha = P.sha256(P.plan_bytes(plan))
    rgb, eid = _rgb(), prism["element_id"]
    for f in plan["frames"]:
        pd = R.prism_depth(prism, f["pose"])
        inst = np.where(pd > 0, eid + 1, 0).astype(np.uint16)
        depth = np.where(pd > 0, np.round(pd * 1000.0), 4000).astype(np.uint16)
        _write_encoded("t5large", sha, f, rgb, inst, depth)
    rows = R.crop_views("t5large")
    assert [r["visible_share"] for r in rows] == [1.0, 1.0]             # both fully visible
    assert [r["counted"] for r in rows] == [False, True]                # the training crops skip a too-large window
    assert [r["reason"] for r in rows] == ["window_too_large", "counted"]
    assert rows[0]["window"] == wins[0] and rows[0]["path"] is None and rows[0]["sha256"] is None
    assert sorted(os.listdir(R.crops_folder("t5large"))) == sorted([rows[1]["key"] + ".jpg", "views.json"])
    assert R.MAX_WINDOW_FRAMES == datagen_post.MAX_WINDOW_FRAMES == 64


def _episode_file(s, ep) -> dict:
    """ep (run_episode's form) in the layout of a Task 3 episode file (dr_isaac._nav_episode, as the real files of
    work/out/samedata/drone/isaac/fd40_det have it): the identity (dr_isaac.IDENTITY) at the top level, then model,
    seconds, code_sha16, reachable and piers, and run_episode's dict (views, fingerprint, path, ...) under "result",
    after a JSON round trip."""
    ident = {"format": I.EPISODE_FORMAT, "dataset": I.DATASET, "policy": ep["policy"], "seed": None, "key": s.key,
             "draw": s.draw, "storey": s.storey_index, "storey_seed": 0, "level": "isaac", "deterministic": True,
             "sample_seed": None}
    assert tuple(ident) == I.IDENTITY
    res = dict(ep, deterministic=True, sample_seed=None)
    doc = dict(ident, model=None, seconds=1.0, code_sha16={}, reachable=list(s.storey.column_ids), piers=[],
               result=res)
    return json.loads(json.dumps(doc))


def test_view_poses_reads_the_episode_file():
    s = _storey()
    ep = _episode(s)
    doc = _episode_file(s, ep)
    assert "views" not in doc and "fingerprint" not in doc              # both only under "result" in the real files
    assert R.view_poses(doc, s) == R.view_poses(ep, s)

    def changed(**result):
        bad = json.loads(json.dumps(doc))
        bad["result"].update(result)
        return bad

    for name, value in (("key", "c052_d02_s4"), ("draw", "c052_d02"), ("storey", 3)):
        with pytest.raises(ValueError, match=name):
            R.view_poses(changed(**{name: value}), s)                     # the result is another storey-draw's
    with pytest.raises(ValueError, match="fingerprint"):
        R.view_poses(changed(fingerprint="0" * 64), s)                    # the file's fingerprint is checked
    no_fp = json.loads(json.dumps(doc))
    del no_fp["result"]["fingerprint"]
    with pytest.raises(ValueError, match="fingerprint"):
        R.view_poses(no_fp, s)                                          # and required in a Task 3 file
    with pytest.raises(ValueError, match="fingerprint"):
        R.view_poses(changed(fingerprint=None), s)                      # a null fingerprint is no fingerprint
    with pytest.raises(ValueError, match="format"):
        R.view_poses(dict(doc, format="drone-isaac-episode/0"), s)
