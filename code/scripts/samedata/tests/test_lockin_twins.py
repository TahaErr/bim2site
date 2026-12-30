"""Tests of scripts/samedata/lockin_twins.py (lock-in protocol v1, Section 6: Gauss twins of the second site).

CPU only, seconds, synthetic inputs: frame names, poses, point tracks, a tiny Gaussian scene written as a Brush-style
PLY, frames that are renders of that scene. Every output goes to pytest's tmp_path (the module's folders are pointed
there); nothing under work/ is written and no real frame is read. The Brush flags are compared with the first site's
reproduce.sh (read only).
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys

import numpy as np
import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.insert(0, _SAMEDATA)

import lockin_twins as L  # noqa: E402

ROOT = L.ROOT


@pytest.fixture(autouse=True)
def _sandbox(tmp_path, monkeypatch):
    """Every folder the module writes or reads (apart from code) points into tmp_path; no LOG.md line."""
    monkeypatch.setattr(L, "LOG_ENABLED", False)
    monkeypatch.setattr(L, "LOCKIN", str(tmp_path / "lockin"))
    monkeypatch.setattr(L, "TWINS", str(tmp_path / "lockin" / "twins"))
    monkeypatch.setattr(L, "SUMMARY", str(tmp_path / "lockin" / "twins_summary.json"))
    monkeypatch.setattr(L, "FRAMES", str(tmp_path / "frames"))
    monkeypatch.setattr(L, "SFM", str(tmp_path / "sfm"))
    monkeypatch.setattr(L, "TEST", str(tmp_path / "realtest"))
    monkeypatch.setattr(L, "REG_DIR", str(tmp_path / "reg"))
    yield


def rand_rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    import gs_render as G
    return G.qvec_to_rotmat(q)


def names_of(clip, n, stride=2):
    return [f"{clip}_{1 + stride * i:04d}_t{(stride * i) / 3:07.2f}s.jpg" for i in range(n)]


# ------------------------------------------------------------------------------------------------ split rules

def test_t_cs_and_time_order():
    assert L.t_cs("S2K1w_0001_t0008.00s.jpg") == 800
    assert L.t_cs("S2K2w_0002_t0012.34s.jpg") == 1234
    with pytest.raises(ValueError):
        L.t_cs("S2K1w_0001.jpg")
    names = names_of("S2K3w", 30)
    assert L.time_order(list(reversed(names))) == names
    with pytest.raises(ValueError):                      # two frames with one time
        L.time_order(["a_0001_t0001.00s.jpg", "a_0002_t0001.00s.jpg"])
    with pytest.raises(ValueError):                      # time order differs from name order
        L.time_order(["a_0002_t0001.00s.jpg", "a_0001_t0002.00s.jpg"])


def test_holdout_every_8th_in_time_order():
    names = names_of("S2K1w", 20)
    ev, tr = L.holdout_split(names)
    assert ev == [names[0], names[8], names[16]]         # LLFF / 3DGS rule: i % 8 == 0
    assert not set(ev) & set(tr) and len(ev) + len(tr) == 20
    assert tr == [n for i, n in enumerate(names) if i % 8]
    ev2, _ = L.holdout_split(L.time_order(names[::-1]))
    assert ev2 == ev


def test_eval_size_follows_brush_max_resolution():
    assert L.eval_size(1920, 1080) == (1280, 720)
    assert L.eval_size(3840, 2160) == (1280, 720)
    assert L.eval_size(1080, 1920) == (720, 1280)
    assert L.eval_size(1000, 800) == (1000, 800)         # never upscaled
    assert L.eval_size(96, 54, 64) == (64, 36)


# ------------------------------------------------------------------------------------------------------ cloud

def test_point_table_counts_distinct_training_views():
    pts = [(7, (0, 0, 1), (1, 2, 3), 0.5, [1, 2, 2, 9]),   # train frames 1, 2 (2 twice) and eval frame 9
           (3, (1, 0, 1), (4, 5, 6), 0.4, [9, 10]),        # eval frames only
           (5, (0, 1, 1), (7, 8, 9), 0.3, [1, 9])]         # one train frame
    tab = L.point_table(iter(pts), {1, 2, 3})
    assert tab["ids"].tolist() == [3, 5, 7]
    assert tab["n_kept"].tolist() == [0, 1, 2]
    assert tab["n_track"].tolist() == [2, 2, 4]
    assert tab["rgb"][2].tolist() == [1, 2, 3] and tab["xyz"][0].tolist() == [1, 0, 1]


def test_select_points_kept2_then_twin_prep_draw():
    rng = np.random.default_rng(1)
    ids = np.arange(1, 5001) * 3
    n_kept = rng.integers(0, 5, size=ids.size)
    keep = L.select_points(ids, n_kept, "kept2", max_points=1000, seed=20261128)
    filt = np.sort(ids[n_kept >= 2])
    expect = np.sort(np.random.default_rng(20261128).choice(filt, 1000, replace=False))
    assert keep.tolist() == expect.tolist()
    full = L.select_points(ids, n_kept, "full", max_points=10**6)
    assert full.tolist() == ids.tolist()                  # twin_prep: no filter, no draw under the cap
    assert L.select_points(ids, n_kept, "kept2", max_points=10**6).tolist() == filt.tolist()
    with pytest.raises(ValueError):
        L.select_points(ids, n_kept, "other")


# ------------------------------------------------------------------------------------------------ text model

def test_text_model_round_trip_and_line_length(tmp_path):
    import gs_render as G
    rng = np.random.default_rng(0)
    names = names_of("S2K2w", 2600, stride=1)[-40:]      # 4-digit ids and long names
    poses = {n: (k, rand_rot(rng), rng.uniform(-60, 60, 3)) for k, n in enumerate(names)}
    img_b = L.images_txt([(n, poses[n][1], poses[n][2]) for n in names])
    assert b"\r" not in img_b
    p = tmp_path / "images.txt"
    p.write_bytes(img_b)
    rt = L.check_images_txt(str(p), names, poses)
    assert rt["longest_line"] <= 120 and rt["max_abs_R"] < 1e-8 and rt["max_abs_t"] < 1e-7
    rows = G.read_colmap_images(p)
    assert [r["name"] for r in rows] == names and [r["image_id"] for r in rows] == list(range(1, 41))
    assert all(r["camera_id"] == 1 for r in rows)
    cam = tmp_path / "cameras.txt"
    cam.write_bytes(L.cameras_txt(1920, 1080, 975.73, 985.9, 960.0, 540.0))
    c = G.read_colmap_cameras(cam)[1]
    assert (c["model"], c["width"], c["height"], c["fx"], c["cy"]) == ("PINHOLE", 1920, 1080, 975.73, 540.0)
    xyz = rng.normal(size=(50, 3))
    pts = tmp_path / "points3D.txt"
    pts.write_bytes(L.points3d_txt(xyz, rng.integers(0, 256, (50, 3)), rng.uniform(0, 2, 50)))
    assert np.abs(G.read_colmap_points3d(pts) - xyz).max() < 1e-6
    with pytest.raises(ValueError):                       # a line over 120 characters is refused
        L.images_txt([("x" * 80 + "_0001_t0000.00s.jpg", np.eye(3), np.zeros(3))])


def test_find_model_and_pose_check(tmp_path):
    clip_dir = tmp_path / "sfm" / "S2K9w"
    for k, (npts, nimg) in enumerate([(10, 3), (500, 40), (12, 4)]):
        d = clip_dir / "sparse" / str(k)
        d.mkdir(parents=True)
        (d / "points3D.bin").write_bytes(struct.pack("<Q", npts) + b"\0" * 16)
        (d / "images.bin").write_bytes(struct.pack("<Q", nimg) + b"\0" * 16)
    assert L.find_model(str(clip_dir), {"points3D": 500, "registered": 40}).endswith(os.path.join("sparse", "1"))
    with pytest.raises(SystemExit):
        L.find_model(str(clip_dir), {"points3D": 500, "registered": 41})
    rng = np.random.default_rng(2)
    poses = {f"f{k}": (k, rand_rot(rng), rng.normal(size=3)) for k in range(5)}
    sfm = {"poses": [{"name": n, "R_cw": v[1].tolist(), "t": v[2].tolist()} for n, v in poses.items()]}
    assert L.check_against_sfm_json(poses, sfm) == {"max_abs_R": 0.0, "max_abs_t": 0.0}
    sfm["poses"][2]["t"][0] += 1e-6
    with pytest.raises(SystemExit):
        L.check_against_sfm_json(poses, sfm)
    with pytest.raises(SystemExit):
        L.check_against_sfm_json(poses, {"poses": sfm["poses"][:4]})


def test_nearest_train_and_registration_scale(tmp_path):
    d, dt = L.nearest_train([[0, 0, 0], [5, 0, 0]], [1.0, 9.0], [[1, 0, 0], [4, 0, 0], [0, 2, 0]], [0.0, 2.0, 8.5])
    assert d.tolist() == [1.0, 1.0] and dt.tolist() == [1.0, 0.5]
    assert L.registration_scale("S2K1w") == (None, None)
    (tmp_path / "realtest" / "bim_s1").mkdir(parents=True)
    (tmp_path / "realtest" / "bim_s1" / "rows.json").write_bytes(
        json.dumps({"plan": "A_Level2", "registration": "_col", "rows": []}).encode())
    (tmp_path / "reg").mkdir()
    (tmp_path / "reg" / "reg_S2K1w__A_Level2_col.json").write_bytes(json.dumps({"scale": 4.25}).encode())
    scale, reg = L.registration_scale("S2K1w")
    assert scale == 4.25 and reg.endswith("reg_S2K1w__A_Level2_col.json")


def test_link_or_copy_refuses_existing(tmp_path):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"frame bytes")
    how = L.link_or_copy(str(src), str(tmp_path / "b.jpg"))
    assert how in ("link", "copy") and (tmp_path / "b.jpg").read_bytes() == b"frame bytes"
    with pytest.raises(FileExistsError):
        L.link_or_copy(str(src), str(tmp_path / "b.jpg"))


def test_prep_refuses_an_existing_twin(tmp_path):
    d = tmp_path / "lockin" / "twins" / "S2K1w"
    d.mkdir(parents=True)
    (d / "prep.json").write_bytes(b"{}\n")
    with pytest.raises(SystemExit, match="never overwritten"):
        L.cmd_prep("S2K1w")
    with pytest.raises(SystemExit):
        L.twin_dir("S2K4w")


# ------------------------------------------------------------------------------------------------------ Brush

def test_brush_flags_are_the_first_sites_reproduce_sh():
    text = open(os.path.join(ROOT, "scripts", "cmp728", "reproduce.sh"), "rb").read().decode("utf-8")
    m = re.search(r'local BFLAGS="([^"]+)"', text)
    assert m and tuple(m.group(1).split()) == L.BRUSH_FLAGS
    # the training call: "$B" "$W/.../data_$fc" $BFLAGS --export-path "$W/.../run_$fc" --seed 0 (quotes escaped)
    calls = re.findall(r'\$BFLAGS --export-path \\"\$W/\S+/run_\$fc\\" --seed 0"', text)
    assert len(calls) == 2                                # the v1 twin and the v2 / v1f / v1f_s2 loop
    cmd = L.brush_command("S2K2w")
    assert cmd[0] == L.BRUSH and cmd[1].endswith("lockin/twins/S2K2w/data")
    assert cmd[2:2 + len(L.BRUSH_FLAGS)] == list(L.BRUSH_FLAGS)
    assert cmd[-4:-2] == ["--export-path", cmd[-3]] and cmd[-3].endswith("lockin/twins/S2K2w/run")
    assert cmd[-2:] == ["--seed", "0"] and "\\" not in "".join(cmd)
    assert "--total-steps" in cmd and cmd[cmd.index("--total-steps") + 1] == "30000"


# ------------------------------------------------------------------------------------------------------- SSIM

def _ssim_3dgs_reference(a, b):
    """3DGS utils/loss_utils.ssim (Kerbl et al. 2023): 2-D Gaussian window, conv2d with zero padding 5."""
    import torch
    import torch.nn.functional as F
    g = torch.tensor(L.gaussian_window(), dtype=torch.float64)
    w = (g[:, None] @ g[None, :])[None, None].expand(3, 1, 11, 11).contiguous()
    x = torch.tensor(a, dtype=torch.float64).permute(2, 0, 1)[None]
    y = torch.tensor(b, dtype=torch.float64).permute(2, 0, 1)[None]

    def c(z):
        return F.conv2d(z, w, padding=5, groups=3)
    mu1, mu2 = c(x), c(y)
    s11, s22, s12 = c(x * x) - mu1 ** 2, c(y * y) - mu2 ** 2, c(x * y) - mu1 * mu2
    m = ((2 * mu1 * mu2 + 1e-4) * (2 * s12 + 9e-4)) / ((mu1 ** 2 + mu2 ** 2 + 1e-4) * (s11 + s22 + 9e-4))
    return float(m.mean())


def test_ssim_is_the_3dgs_definition():
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 1, (37, 53, 3))
    b = np.clip(a + rng.normal(0, 0.1, a.shape), 0, 1)
    assert abs(L.ssim(a, a) - 1.0) < 1e-12
    s = L.ssim(a, b)
    assert 0.0 < s < 0.99
    assert abs(s - _ssim_3dgs_reference(a, b)) < 1e-10
    g = L.gaussian_window()
    assert g.size == 11 and abs(g.sum() - 1) < 1e-15 and g.argmax() == 5
    with pytest.raises(ValueError):
        L.ssim(a, b[:, :-1])


# ------------------------------------------------------------------------------- eval and summary (synthetic)

def write_ply(path, means, colours_dc, opacity_logit=2.5, log_scale=np.log(0.12)):
    n = len(means)
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    head += "".join(f"property float {p}\n" for p in props) + "end_header\n"
    arr = np.zeros((n, len(props)), np.float32)
    arr[:, 0:3] = means
    arr[:, 3:6] = colours_dc
    arr[:, 6] = opacity_logit
    arr[:, 7:10] = log_scale
    arr[:, 10] = 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head.encode() + arr.astype("<f4").tobytes())


def make_twin(tmp_path, clip, n_eval=3, W=96, H=54, seed=0):
    """A prepared and trained synthetic twin: PLY, cameras.txt, points3D.txt, eval_poses.json, prep.json and the
    held-out frames (renders of the same scene at full size, stored losslessly)."""
    import cv2
    import torch
    import gs_render as G
    rng = np.random.default_rng(seed)
    tdir = tmp_path / "lockin" / "twins" / clip
    means = np.c_[rng.uniform(-1.2, 1.2, (60, 2)), rng.uniform(2.0, 4.0, 60)]
    write_ply(tdir / "run" / "export_30000.ply", means, rng.uniform(-1, 1, (60, 3)))
    sp = tdir / "data" / "sparse" / "0"
    sp.mkdir(parents=True)
    fx = fy = 80.0
    cx, cy = W / 2, H / 2
    (sp / "cameras.txt").write_bytes(L.cameras_txt(W, H, fx, fy, cx, cy))
    (sp / "points3D.txt").write_bytes(L.points3d_txt(means, np.full((60, 3), 128), np.zeros(60)))
    scene = G.load_ply(str(tdir / "run" / "export_30000.ply"))
    fdir = tmp_path / "frames" / clip
    fdir.mkdir(parents=True)
    frames = []
    for k in range(n_eval):
        name = f"{clip}_{1 + 16 * k:04d}_t{16 * k / 3:07.2f}s.jpg"
        R, t = np.eye(3), np.array([0.1 * k, 0.0, 0.0])
        with torch.no_grad():
            img = G.render(scene, R, t, fx, fy, cx, cy, W, H)
        ok, buf = cv2.imencode(".png", np.ascontiguousarray(G.to_uint8(img)[:, :, ::-1]))
        data = buf.tobytes()                              # lossless bytes under a .jpg name; decoded by content
        (fdir / name).write_bytes(data)
        frames.append({"name": name, "t_s": 16 * k / 3, "order_index": 8 * k, "R_wc": R.tolist(),
                       "tvec": t.tolist(), "nearest_train_dist_sfm": 0.05 * (k + 1),
                       "nearest_train_dist_m": 0.2 * (k + 1), "nearest_train_dt_s": 0.67,
                       "sha256": L.sha256_bytes(data)})
    doc = {"clip": clip, "eval_wh": list(L.eval_size(W, H)), "frames": frames}
    pb = L.json_bytes(doc)
    (tdir / "eval_poses.json").write_bytes(pb)
    (tdir / "prep.json").write_bytes(L.json_bytes({"sha256": {"eval_poses.json": L.sha256_bytes(pb)}}))
    return tdir


def test_eval_and_summary_on_synthetic_twins(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "MAX_RES", 64)
    for k, clip in enumerate(L.CLIPS):
        make_twin(tmp_path, clip, seed=k)
    with pytest.raises(SystemExit, match="waits"):
        L.cmd_summary()
    res = L.cmd_eval("S2K1w", device="cpu", keep=True)
    assert res["n_eval"] == 3 and res["eval_wh"] == [64, 36] and res["device"] == "cpu"
    assert res["psnr_db"]["mean"] > 25 and res["ssim"]["mean"] > 0.8       # the frames are renders of the twin
    assert res["bar"]["pass"] is True and res["bar"]["bar_db"] == 20.0
    assert res["frame_check"]["identity_is_best"] and res["frame_check"]["identity_median_m_sfm"] < 1e-6
    assert res["brush_split"] is None
    assert all(0 <= r["uncovered_share"] <= 1 for r in res["rows"])
    kept = tmp_path / "lockin" / "twins" / "S2K1w" / "eval_renders_30000"
    assert len(os.listdir(kept)) == 3
    raw = (tmp_path / "lockin" / "twins" / "S2K1w" / "twin_eval.json").read_bytes()
    tmp = str(tmp_path).replace("\\", "/").encode()  # absolute tmp paths are long; real outputs hold relative ones
    assert b"\r" not in raw and max(len(line) for line in raw.split(b"\n") if tmp not in line) <= 120
    with pytest.raises(SystemExit, match="never overwritten"):
        L.cmd_eval("S2K1w", device="cpu")
    lim = L.cmd_eval("S2K2w", device="cpu", limit=2)
    assert lim["n_eval"] == 2 and (tmp_path / "lockin" / "twins" / "S2K2w" / "twin_eval_limit2.json").is_file()
    assert not (tmp_path / "lockin" / "twins" / "S2K2w" / "eval_renders_30000").exists()
    L.cmd_eval("S2K2w", device="cpu")
    assert not (tmp_path / "lockin" / "twins_summary.json").exists()
    L.cmd_eval("S2K3w", device="cpu")                    # the third eval writes the summary
    summ = json.loads((tmp_path / "lockin" / "twins_summary.json").read_bytes())
    assert [r["storey"] for r in summ["storeys"]] == [1, 2, 3] and summ["all_pass"] is True
    assert summ["storeys"][0]["label"] == "1. kat"
    with pytest.raises(SystemExit, match="never overwritten"):
        L.cmd_summary()


def test_eval_refuses_changed_frames_and_poses(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "MAX_RES", 64)
    tdir = make_twin(tmp_path, "S2K1w")
    f = tmp_path / "frames" / "S2K1w" / os.listdir(tmp_path / "frames" / "S2K1w")[0]
    f.write_bytes(f.read_bytes() + b"\0")
    with pytest.raises(SystemExit, match="changed since prep"):
        L.cmd_eval("S2K1w", device="cpu")
    (tdir / "eval_poses.json").write_bytes((tdir / "eval_poses.json").read_bytes() + b" ")
    with pytest.raises(SystemExit, match="changed since prep"):
        L.cmd_eval("S2K1w", device="cpu")


def test_summary_bar_is_per_storey():
    def e(mean):
        return {"n_eval": 10, "psnr_db": {"mean": mean, "median": mean, "sd": 1.0}, "ssim": {"mean": 0.7},
                "uncovered_share": {"mean": 0.01}}
    s = L.summarize({"S2K3w": e(19.99), "S2K1w": e(20.0), "S2K2w": e(30.0)})
    assert [r["pass"] for r in s["storeys"]] == [True, True, False]
    assert s["all_pass"] is False
    assert abs(s["mean_of_storey_means_psnr_db"] - (20.0 + 30.0 + 19.99) / 3) < 1e-12
