"""Gauss twins of the second site's three 11 Nov storey walks (lock-in protocol v1, Section 6).

Protocol (docs/superpowers/specs/2026-12-20-lockin-protocol.md, Section 6): one twin per registered 11 Nov storey walk
(S2K1w, S2K2w, S2K3w = storeys 1, 2, 3), Brush v0.3.0 with the first site's twin settings (30,000 steps, seed 0,
scripts/cmp728 twin_prep.py and reproduce.sh flags), every 8th registered frame held out by time order; fidelity =
PSNR and SSIM on the held-out frames at Brush's eval resolution (gs_render.psnr); bar: storey mean PSNR >= 20 dB.
Nobody views a frame or a render: code reads them, results are numbers only; nothing goes to the cloud.

CLI (from the project root; CPU steps with CUDA_VISIBLE_DEVICES=-1)
  python -B scripts/samedata/lockin_twins.py prep   --clip S2K1w|S2K2w|S2K3w|all [--cloud kept2|full]   CPU
  python -B scripts/samedata/lockin_twins.py verify --clip C|all                                        CPU
  python -B scripts/samedata/lockin_twins.py train  --clip C [--dry-run]                                GPU (Brush)
  python -B scripts/samedata/lockin_twins.py eval   --clip C [--device cuda|cpu] [--keep] [--step 30000] [--limit N]
  python -B scripts/samedata/lockin_twins.py summary                                                    CPU

Layout (work/out/samedata/lockin/twins/<clip>/)
  data/images/<frame>.jpg       hard links (or copies) of the TRAINING frames only (Brush reads them)
  data/sparse/0/cameras.txt, images.txt, points3D.txt   COLMAP text model of the training frames (twin_prep format)
  train_frames.txt, eval_frames.txt   frame names in time order (eval = the held-out every-8th frames)
  eval_poses.json               camera and world-to-camera poses of the held-out frames (same world frame as sparse/0)
  frames_sha256.tsv             name, role (train/eval), sha256 of every registered frame
  prep.json                     counts, checks, hashes, the Brush command line (written last)
  run/                          Brush export path: export_30000.ply, eval_30000/*.png (Brush's own 1-in-20 split)
  train.log, train.json         Brush output and the run record
  twin_eval.json                per held-out frame PSNR, SSIM, diagnostics; storey summary and the 20 dB bar
  eval_renders_<step>/          only with --keep: the renders as PNG (never viewed)
work/out/samedata/lockin/twins_summary.json   the three storeys and the bar, written once all three are evaluated

Rulings (where the protocol is silent; the option a careful reviewer would want)
 R1 Holdout. Registered frames = the images of the clip's largest SfM model (the one sfm.json and the test selection
    use; found by its point and image counts, every pose then checked against sfm.json). Time order = the integer
    hundredths of a second in the frame name (= name order, asserted). 0-based index i; held out iff i % 8 == 0: the
    LLFF / Mip-NeRF 360 / 3DGS test split (llffhold = 8), here in time order. Held-out frames are neither in
    images.txt nor in images/ (twin_prep's rule), so every eval render is a novel view.
 R2 Initial cloud ('kept2', default). twin_prep wrote the full model's points, so points seen only in held-out
    frames leaked into the initial cloud; the first site's own audit called this a limitation and its clean twin
    (twin_clean.py, v2) dropped held-out track elements. kept2 keeps a point iff at least 2 distinct TRAINING frames
    observe it (v2's track rule; positions are not re-triangulated, so positions and poses still come from the full
    bundle adjustment, a stated limitation). Then twin_prep's draw: sorted ids, at most 600,000 (reproduce.sh
    --max-points 600000), np.sort(default_rng(20261128).choice(ids, 600000, replace=False)). '--cloud full' is
    twin_prep's exact cloud (recorded, not the default).
 R3 Camera. PINHOLE from the first four OPENCV parameters (twin_prep; k1 about 0.006 is ignored, as at the first
    site); the eval renders use the same pinhole read back from cameras.txt. twin_prep.check_poses must give a median
    reprojection error <= 3 px (its bound).
 R4 Number format. images.txt carries the quaternion with %.9f and the translation with %.7f (twin_prep: %.12f and
    %.9f) so that each line stays within 120 characters (night rules); the round-trip error is recorded (rotation
    < 1e-8, translation < 1e-7 SfM units, both far below a pixel).
 R5 Images. A hard link to work/frames/<clip>/<frame> when both lie on one volume (Brush only reads them), else a
    byte copy (shutil.copy2); on this machine work/frames is a junction to drive D:, so the frames are copied. Disk
    space is checked first as if every frame were copied. Frame bytes are hashed (frames_sha256.tsv); verify checks
    every copy against its hash and eval the hash of every held-out frame it reads.
 R6 Brush. The v0.3.0 binary's sha256 must equal the first site's (README: 37e46cbf...). Flags = reproduce.sh's
    BFLAGS, then --export-path and --seed 0, in that order. Brush's --eval-split-every 20 also keeps every 20th
    TRAINING-set frame out of training (first site, twin_diag.py: 'never trained on'); kept as in v1. Brush's eval
    PNGs of that split serve a renderer check and an interpolation reference only, never the bar.
 R7 Eval resolution. Brush's --max-resolution 1280 scales the longer side to 1280 (1920x1080 -> 1280x720; no
    upscaling). Render: gs_render.render(..., width=W, height=H, out_size=(1280, 720)), the call of
    gs_render.validate that matched Brush's own eval renders at 58.9 dB, black background as Brush's eval. Reference:
    the real frame reduced with cv2.INTER_AREA (twin_diag.py --matched-res). PSNR = gs_render.psnr (float render
    against the uint8 frame / 255, all pixels and channels).
 R8 SSIM. The 3DGS reference definition (Kerbl et al. 2023, utils/loss_utils.ssim, after Wang et al. 2004): 11x11
    Gaussian window, sigma 1.5, zero padding with 'same' size, C1 = 0.01^2, C2 = 0.03^2, data range 1, mean over
    pixels and the RGB channels; float64 on the CPU so the number does not depend on the render device.
 R9 Bar. Storey mean PSNR over its held-out frames >= 20.0 dB, each storey by itself; the mean of the three storey
    means is descriptive only. A failed bar is a result.
 R10 Diagnostics (descriptive, never a bar): nearest training camera (SfM units, and metres through the similarity
    scale of the registration the storey's test set uses), time gap to it, share of pixels the twin leaves uncovered
    (alpha < 0.5, shown as black), Spearman of PSNR with distance; frame check (gs_render.frame_evidence: identity
    must be the best of the 48 signed axis maps); renderer check (our render against up to 5 of Brush's eval PNGs);
    Brush's own split (its PNGs against the reduced frames).
 R11 Outputs are never overwritten: prep builds data/ in a temporary folder and renames it at the end, prep.json is
    written last; eval refuses an existing twin_eval.json (a --limit run writes twin_eval_limit<N>.json); the summary
    is written once, when all three twin_eval.json exist. Each revision of this script that wrote a real output is
    kept byte for byte as twins/code/lockin_twins_<first 16 hex of its sha256>.py (prep.json and twin_eval.json
    record the full sha256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CMP728 = os.path.join(ROOT, "scripts", "cmp728")
if CMP728 not in sys.path:
    sys.path.insert(0, CMP728)

SFM = os.path.join(ROOT, "work", "out", "samedata", "realtest", "loc", "sfm")
REG_DIR = os.path.join(ROOT, "work", "out", "samedata", "realtest", "loc", "out")
TEST = os.path.join(ROOT, "work", "out", "samedata", "realtest")
FRAMES = os.path.join(ROOT, "work", "frames")
LOCKIN = os.path.join(ROOT, "work", "out", "samedata", "lockin")
TWINS = os.path.join(LOCKIN, "twins")
SUMMARY = os.path.join(LOCKIN, "twins_summary.json")
LOG_ENABLED = True                              # tests switch this off; full runs append one line to LOG.md

CLIPS = {"S2K1w": 1, "S2K2w": 2, "S2K3w": 3}    # the registered 11 Nov storey walks (realtest_loc.CLIPS)
HOLD_EVERY, HOLD_PHASE = 8, 0                   # R1
MIN_KEPT_VIEWS = 2                              # R2
MAX_POINTS, POINT_SEED = 600_000, 20261128      # reproduce.sh --max-points 600000; twin_prep's seed
POSE_CHECK_MAX_PX = 3.0                         # twin_prep.make's bound
Q_FMT, T_FMT = "%.9f", "%.7f"                   # R4
MAX_LINE = 120
BRUSH = os.environ.get("BRUSH", "brush_app")
BRUSH_SHA256 = "37e46cbf808b9983dd15a5f9a25328dbe43e7e06d53c4f59fbeaeb10e3a5b34a"
STEPS, BRUSH_SEED, MAX_RES = 30000, 0, 1280
BRUSH_FLAGS = ("--total-steps", "30000", "--max-resolution", "1280", "--max-splats", "3000000",
               "--eval-split-every", "20", "--eval-every", "30000", "--eval-save-to-disk", "--export-every", "30000")
BAR_DB = 20.0
SSIM_WIN, SSIM_SIGMA, SSIM_K1, SSIM_K2 = 11, 1.5, 0.01, 0.03
DISK_MARGIN = 2 << 30                           # bytes kept free beyond a full copy of the training frames
RENDER_CHECK_N = 5
FRAME_CHECK_N = 2000                            # Gaussian means sampled by the frame check (20,000 took ~2 min on CPU)
TRE = re.compile(r"_t(\d+)\.(\d{2})s\.jpg$")


# ------------------------------------------------------------------------------------------------ small helpers

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: str) -> str:
    """Path relative to the project root with forward slashes (absolute when outside it)."""
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:                          # another drive
        return p.replace("\\", "/")
    return (p if r.startswith("..") else r).replace("\\", "/")


def fwd(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/")


def write_new(path: str, data: bytes) -> None:
    """Write bytes to a NEW file (refuses an existing one); LF content is the caller's duty."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as f:
        f.write(data)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def load_json(path: str):
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def twin_dir(clip: str) -> str:
    if clip not in CLIPS:
        raise SystemExit(f"unknown clip {clip!r}; one of {sorted(CLIPS)}")
    return os.path.join(TWINS, clip)


def log(text: str) -> None:
    if not LOG_ENABLED:
        return
    sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
    import paths
    paths.log_line(text)


def t_cs(name: str) -> int:
    """Frame time in integer hundredths of a second from '<clip>_NNNN_tSSSS.SSs.jpg'."""
    m = TRE.search(name)
    if not m:
        raise ValueError(f"no frame time in {name!r}")
    return int(m.group(1)) * 100 + int(m.group(2))


def time_order(names) -> list:
    """Names sorted by frame time; the time order must equal the name order and the times must be distinct."""
    out = sorted(names, key=lambda n: (t_cs(n), n))
    if out != sorted(names):
        raise ValueError("time order differs from name order")
    ts = [t_cs(n) for n in out]
    if any(b <= a for a, b in zip(ts, ts[1:])):
        raise ValueError("two frames share a time")
    return out


def holdout_split(names_in_time_order, every: int = HOLD_EVERY, phase: int = HOLD_PHASE):
    """(eval, train): index i is held out iff i % every == phase (R1)."""
    ev = [n for i, n in enumerate(names_in_time_order) if i % every == phase]
    tr = [n for i, n in enumerate(names_in_time_order) if i % every != phase]
    return ev, tr


def eval_size(width: int, height: int, max_res: int | None = None):
    """Brush's image size under --max-resolution: the longer side scaled to max_res, never upscaled (R7)."""
    max_res = MAX_RES if max_res is None else max_res
    s = min(1.0, max_res / max(width, height))
    return int(round(width * s)), int(round(height * s))


# ---------------------------------------------------------------------------------------------- model and cloud

def bin_count(path: str) -> int:
    """The leading uint64 count of a COLMAP .bin file (number of points or images)."""
    with open(path, "rb") as f:
        head = f.read(8)
    if len(head) != 8:
        raise ValueError(f"short file {path}")
    return int(np.frombuffer(head, "<u8")[0])


def find_model(clip_dir: str, sfm: dict) -> str:
    """The sparse/<k> folder whose point and image counts equal sfm.json's (run_sfm's 'best model')."""
    sp = os.path.join(clip_dir, "sparse")
    hits = []
    for k in sorted(os.listdir(sp)):
        d = os.path.join(sp, k)
        if not (k.isdigit() and os.path.isfile(os.path.join(d, "points3D.bin"))):
            continue
        if (bin_count(os.path.join(d, "points3D.bin")) == sfm["points3D"]
                and bin_count(os.path.join(d, "images.bin")) == sfm["registered"]):
            hits.append(d)
    if len(hits) != 1:
        raise SystemExit(f"{clip_dir}: {len(hits)} sparse models match sfm.json (need exactly 1)")
    return hits[0]


def check_against_sfm_json(poses: dict, sfm: dict) -> dict:
    """Every registered image of the model has sfm.json's pose (same names; R and t equal to 1e-9)."""
    js = {p["name"]: p for p in sfm["poses"]}
    if set(js) != set(poses):
        raise SystemExit(f"model images differ from sfm.json poses ({len(poses)} vs {len(js)})")
    dr = max(float(np.abs(np.asarray(js[n]["R_cw"]) - poses[n][1]).max()) for n in poses)
    dt = max(float(np.abs(np.asarray(js[n]["t"]) - poses[n][2]).max()) for n in poses)
    if dr > 1e-9 or dt > 1e-9:
        raise SystemExit(f"model poses differ from sfm.json (R {dr:.2e}, t {dt:.2e})")
    return {"max_abs_R": dr, "max_abs_t": dt}


def point_table(points, train_ids: set) -> dict:
    """points: iterable of (point id, xyz, rgb, error, image ids of the track). Arrays sorted by id with the number
    of distinct training frames that observe each point (n_kept) and the track length (n_track)."""
    ids, xyz, rgb, err, n_kept, n_track = [], [], [], [], [], []
    for pid, p, c, e, imgs in points:
        ids.append(int(pid))
        xyz.append(p)
        rgb.append(c)
        err.append(float(e))
        n_kept.append(len({i for i in imgs if i in train_ids}))
        n_track.append(len(imgs))
    order = np.argsort(np.asarray(ids, np.int64), kind="stable")
    return {"ids": np.asarray(ids, np.int64)[order], "xyz": np.asarray(xyz, np.float64).reshape(-1, 3)[order],
            "rgb": np.asarray(rgb, np.int64).reshape(-1, 3)[order], "err": np.asarray(err, np.float64)[order],
            "n_kept": np.asarray(n_kept, np.int64)[order], "n_track": np.asarray(n_track, np.int64)[order]}


def select_points(ids, n_kept, cloud: str = "kept2", min_views: int = MIN_KEPT_VIEWS,
                  max_points: int = MAX_POINTS, seed: int = POINT_SEED):
    """Sorted ids of the written cloud: the kept2 filter (R2), then twin_prep's draw on what is left."""
    ids = np.asarray(ids, np.int64)
    if cloud == "kept2":
        ids = ids[np.asarray(n_kept) >= min_views]
    elif cloud != "full":
        raise ValueError(cloud)
    ids = np.sort(ids)
    if len(ids) > max_points:
        ids = np.sort(np.random.default_rng(seed).choice(ids, max_points, replace=False))
    return ids


def rotmat_to_qvec(R) -> np.ndarray:
    import twin_prep as TP
    return TP.rot_to_quat_wxyz(np.asarray(R, np.float64))


def cameras_txt(width: int, height: int, fx: float, fy: float, cx: float, cy: float) -> bytes:
    return ("# Camera list\n1 PINHOLE %d %d %.6f %.6f %.6f %.6f\n" % (width, height, fx, fy, cx, cy)).encode()


def images_txt(rows) -> bytes:
    """rows: (name, R world-to-camera, t) in the order to write; ids 1..n, camera 1, empty 2D-point lines."""
    out = ["# Image list\n"]
    fmt = "%d " + " ".join([Q_FMT] * 4) + " " + " ".join([T_FMT] * 3) + " 1 %s\n"
    for k, (name, R, t) in enumerate(rows, 1):
        line = fmt % (k, *rotmat_to_qvec(R), *np.asarray(t, np.float64), name)
        if len(line) - 1 > MAX_LINE:
            raise ValueError(f"images.txt line over {MAX_LINE} characters: {name}")
        out.append(line + "\n")
    return "".join(out).encode()


def points3d_txt(xyz, rgb, err) -> bytes:
    out = ["# 3D point list\n"]
    for k, ((x, y, z), (r, g, b), e) in enumerate(zip(np.asarray(xyz), np.asarray(rgb), np.asarray(err)), 1):
        out.append("%d %.6f %.6f %.6f %d %d %d %.4f\n" % (k, x, y, z, int(r), int(g), int(b), float(e)))
    return "".join(out).encode()


def nearest_train(eval_c, eval_t, train_c, train_t):
    """(distance to the nearest training camera centre, time gap to the nearest training frame) per eval frame."""
    ec, tc = np.asarray(eval_c, np.float64), np.asarray(train_c, np.float64)
    d = np.sqrt(((ec[:, None, :] - tc[None, :, :]) ** 2).sum(-1)).min(1)
    dt = np.abs(np.asarray(eval_t, np.float64)[:, None] - np.asarray(train_t, np.float64)[None, :]).min(1)
    return d, dt


def registration_scale(clip: str):
    """(metres per SfM unit, registration file) of the registration the storey's test set uses, or (None, None)."""
    rows = os.path.join(TEST, f"bim_s{CLIPS[clip]}", "rows.json")
    if not os.path.isfile(rows):
        return None, None
    head = load_json(rows)
    tag = head.get("registration") or ""
    tag = "" if tag == "register_sfm" else tag
    reg = os.path.join(REG_DIR, f"reg_{clip}__{head.get('plan')}{tag}.json")
    if not os.path.isfile(reg):
        return None, None
    return float(load_json(reg)["scale"]), rel(reg)


def link_or_copy(src: str, dst: str) -> str:
    """'link' (hard link) or 'copy' (when the link fails); refuses an existing dst."""
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def brush_command(clip: str) -> list:
    """reproduce.sh: "$B" "$W/data" $BFLAGS --export-path "$W/run" --seed 0 (R6)."""
    d = twin_dir(clip)
    return [BRUSH, fwd(os.path.join(d, "data")), *BRUSH_FLAGS, "--export-path", fwd(os.path.join(d, "run")),
            "--seed", str(BRUSH_SEED)]


# ------------------------------------------------------------------------------------------------------- prep

def cmd_prep(clip: str, cloud: str = "kept2") -> dict:
    t0 = time.time()
    tdir = twin_dir(clip)
    data = os.path.join(tdir, "data")
    for p in (os.path.join(tdir, "prep.json"), data):
        if os.path.exists(p):
            raise SystemExit(f"{clip}: {rel(p)} exists; outputs are never overwritten")
    cdir = os.path.join(SFM, clip)
    sfm = load_json(os.path.join(cdir, "sfm.json"))
    model = find_model(cdir, sfm)
    import pycolmap
    import twin_prep as TP
    rec = pycolmap.Reconstruction(model)
    med_px, n_px = TP.check_poses(rec)
    if med_px > POSE_CHECK_MAX_PX:
        raise SystemExit(f"{clip}: pose check failed, median reprojection {med_px:.2f} px")
    cams = list(rec.cameras.values())
    if len(cams) != 1 or cams[0].model.name != "OPENCV":
        raise SystemExit(f"{clip}: expected one OPENCV camera")
    cam = cams[0]
    W, H = int(cam.width), int(cam.height)
    params = [float(p) for p in cam.params]
    fx, fy, cx, cy = params[:4]
    poses = {}
    for iid, im in rec.images.items():
        if im.has_pose:
            R, t = TP.cam_from_world(im)
            poses[im.name] = (int(iid), R, t)
    json_check = check_against_sfm_json(poses, sfm)
    names = time_order(list(poses))
    ev, tr = holdout_split(names)
    fdir = os.path.join(FRAMES, clip)
    from PIL import Image
    sizes, nbytes = set(), {}
    for n in names:
        p = os.path.join(fdir, n)
        if not os.path.isfile(p):
            raise SystemExit(f"{clip}: registered frame missing on disk: {n}")
        with Image.open(p) as im:
            sizes.add(im.size)
        nbytes[n] = os.path.getsize(p)
    if sizes != {(W, H)}:
        raise SystemExit(f"{clip}: frame sizes {sorted(sizes)} differ from the camera {W}x{H}")
    train_ids = {poses[n][0] for n in tr}
    tab = point_table(((pid, p.xyz, p.color, p.error, [e.image_id for e in p.track.elements])
                       for pid, p in rec.points3D.items()), train_ids)
    n_model_points = int(len(tab["ids"]))
    del rec
    keep = select_points(tab["ids"], tab["n_kept"], cloud)
    pos = np.searchsorted(tab["ids"], keep)
    # texts, built and checked in memory first
    cam_b = cameras_txt(W, H, fx, fy, cx, cy)
    img_b = images_txt([(n, poses[n][1], poses[n][2]) for n in tr])
    pts_b = points3d_txt(tab["xyz"][pos], tab["rgb"][pos], tab["err"][pos])
    # disk: as if every training frame were copied
    need = sum(nbytes[n] for n in tr) + len(cam_b) + len(img_b) + len(pts_b) + DISK_MARGIN
    free0 = shutil.disk_usage(LOCKIN if os.path.isdir(LOCKIN) else ROOT).free
    if free0 < need:
        raise SystemExit(f"{clip}: {free0 / 2**30:.1f} GiB free, {need / 2**30:.1f} GiB needed")
    os.makedirs(tdir, exist_ok=True)
    tmp = os.path.join(tdir, "data.tmp-%s-%d" % (time.strftime("%Y%m%d%H%M%S"), os.getpid()))
    write_new(os.path.join(tmp, "sparse", "0", "cameras.txt"), cam_b)
    write_new(os.path.join(tmp, "sparse", "0", "images.txt"), img_b)
    write_new(os.path.join(tmp, "sparse", "0", "points3D.txt"), pts_b)
    roundtrip = check_images_txt(os.path.join(tmp, "sparse", "0", "images.txt"), tr, poses)
    os.makedirs(os.path.join(tmp, "images"))
    methods = {"link": 0, "copy": 0}
    for n in tr:
        methods[link_or_copy(os.path.join(fdir, n), os.path.join(tmp, "images", n))] += 1
    os.rename(tmp, data)
    # hashes of every registered frame (eval checks the held-out ones when it reads them)
    fsha = {n: sha256_file(os.path.join(fdir, n)) for n in names}
    role = {n: "eval" for n in ev}
    role.update({n: "train" for n in tr})
    tsv = "".join(f"{n}\t{role[n]}\t{fsha[n]}\n" for n in names).encode()
    write_new(os.path.join(tdir, "frames_sha256.tsv"), tsv)
    write_new(os.path.join(tdir, "train_frames.txt"), ("\n".join(tr) + "\n").encode())
    write_new(os.path.join(tdir, "eval_frames.txt"), ("\n".join(ev) + "\n").encode())
    centre = {n: -poses[n][1].T @ poses[n][2] for n in names}
    d, dt = nearest_train([centre[n] for n in ev], [t_cs(n) / 100 for n in ev],
                          [centre[n] for n in tr], [t_cs(n) / 100 for n in tr])
    scale, reg = registration_scale(clip)
    eval_frames = []
    for k, n in enumerate(ev):
        R, t = poses[n][1], poses[n][2]
        eval_frames.append({"name": n, "t_s": t_cs(n) / 100, "order_index": names.index(n),
                            "R_wc": R.tolist(), "tvec": t.tolist(), "qvec_wxyz": rotmat_to_qvec(R).tolist(),
                            "centre": centre[n].tolist(), "nearest_train_dist_sfm": float(d[k]),
                            "nearest_train_dist_m": None if scale is None else float(d[k] * scale),
                            "nearest_train_dt_s": float(dt[k]), "sha256": fsha[n]})
    ew, eh = eval_size(W, H)
    poses_doc = {"format": "lockin-twin-eval-poses/1", "clip": clip, "storey": CLIPS[clip],
                 "world": "COLMAP world frame of the source model = data/sparse/0 (poses copied unchanged)",
                 "camera": {"model": "PINHOLE", "width": W, "height": H, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                            "opencv_params": params},
                 "eval_wh": [ew, eh], "sfm_to_m": scale, "registration": reg, "frames": eval_frames}
    poses_b = json_bytes(poses_doc)
    write_new(os.path.join(tdir, "eval_poses.json"), poses_b)
    sp = os.path.join(data, "sparse", "0")
    info = {
        "format": "lockin-twin-prep/1", "protocol": "lock-in v1 Section 6", "clip": clip, "storey": CLIPS[clip],
        "source_model": rel(model), "sfm_json": rel(os.path.join(cdir, "sfm.json")),
        "source_sha256": {f: sha256_file(os.path.join(model, f)) for f in sorted(os.listdir(model))},
        "sfm_json_sha256": sha256_file(os.path.join(cdir, "sfm.json")), "sfm_json_pose_check": json_check,
        "frames_dir": rel(fdir), "frames_on_disk": len([f for f in os.listdir(fdir) if f.endswith(".jpg")]),
        "n_registered": len(names), "n_train": len(tr), "n_eval": len(ev),
        "holdout": {"rule": "i % 8 == 0 over registered frames in time order (0-based)", "every": HOLD_EVERY,
                    "phase": HOLD_PHASE, "first_eval": ev[0], "last_eval": ev[-1]},
        "camera_opencv": params, "width": W, "height": H, "pinhole_written": [fx, fy, cx, cy],
        "pose_check_median_px": med_px, "pose_check_n": n_px, "images_txt_roundtrip": roundtrip,
        "cloud": {"rule": cloud, "min_kept_views": MIN_KEPT_VIEWS if cloud == "kept2" else None,
                  "n_model": n_model_points, "n_after_filter": int((tab["n_kept"] >= MIN_KEPT_VIEWS).sum())
                  if cloud == "kept2" else n_model_points,
                  "n_seen_only_by_eval_frames": int((tab["n_kept"] == 0).sum()),
                  "n_written": int(len(keep)), "max_points": MAX_POINTS, "seed": POINT_SEED},
        "images": {"n": len(tr), **methods, "bytes_if_copied": int(sum(nbytes[n] for n in tr))},
        "disk_free_gib_before": round(free0 / 2**30, 2),
        "disk_free_gib_after": round(shutil.disk_usage(tdir).free / 2**30, 2),
        "eval_wh": [ew, eh], "sfm_to_m": scale, "registration": reg,
        "sha256": {"cameras.txt": sha256_file(os.path.join(sp, "cameras.txt")),
                   "images.txt": sha256_file(os.path.join(sp, "images.txt")),
                   "points3D.txt": sha256_file(os.path.join(sp, "points3D.txt")),
                   "eval_poses.json": sha256_bytes(poses_b), "frames_sha256.tsv": sha256_bytes(tsv),
                   "train_names": sha256_bytes(("\n".join(tr) + "\n").encode()),
                   "eval_names": sha256_bytes(("\n".join(ev) + "\n").encode())},
        "brush_command": brush_command(clip), "brush_sha256_expected": BRUSH_SHA256,
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "twin_prep_sha256": sha256_file(os.path.join(CMP728, "twin_prep.py")),
        "seconds": round(time.time() - t0, 1)}
    write_new(os.path.join(tdir, "prep.json"), json_bytes(info))
    print(json.dumps({k: info[k] for k in ("clip", "n_registered", "n_train", "n_eval", "cloud", "images",
                                           "pose_check_median_px", "eval_wh", "seconds")}, indent=1))
    return info


def check_images_txt(path: str, names: list, poses: dict) -> dict:
    """Read a written images.txt back as gs_render does and compare with the source poses (R4)."""
    import gs_render as G
    rows = G.read_colmap_images(path)
    with open(path, "rb") as f:
        img_b = f.read()
    if [r["name"] for r in rows] != list(names):
        raise SystemExit("images.txt names differ from the training list")
    dr = max(float(np.abs(r["R"] - poses[r["name"]][1]).max()) for r in rows)
    dt = max(float(np.abs(r["tvec"] - poses[r["name"]][2]).max()) for r in rows)
    if dr > 1e-8 or dt > 1e-7:
        raise SystemExit(f"images.txt round trip too coarse (R {dr:.2e}, t {dt:.2e})")
    longest = max(len(l) for l in img_b.decode().split("\n"))
    return {"max_abs_R": dr, "max_abs_t": dt, "longest_line": longest}


# ----------------------------------------------------------------------------------------------------- verify

def cmd_verify(clip: str) -> dict:
    """Re-read a prepared twin folder and check it against prep.json and the source (prints; writes nothing)."""
    import gs_render as G
    tdir = twin_dir(clip)
    info = load_json(os.path.join(tdir, "prep.json"))
    sp = os.path.join(tdir, "data", "sparse", "0")
    for f in ("cameras.txt", "images.txt", "points3D.txt"):
        if sha256_file(os.path.join(sp, f)) != info["sha256"][f]:
            raise SystemExit(f"{clip}: {f} changed since prep")
        raw = open(os.path.join(sp, f), "rb").read()
        if b"\r" in raw:
            raise SystemExit(f"{clip}: {f} is not LF")
    tr = open(os.path.join(tdir, "train_frames.txt"), "rb").read().decode().split()
    ev = open(os.path.join(tdir, "eval_frames.txt"), "rb").read().decode().split()
    rows = G.read_colmap_images(os.path.join(sp, "images.txt"))
    names = [r["name"] for r in rows]
    imgs = sorted(os.listdir(os.path.join(tdir, "data", "images")))
    leak = sorted((set(names) | set(imgs)) & set(ev))
    sfm = load_json(os.path.join(SFM, clip, "sfm.json"))
    js = {p["name"]: p for p in sfm["poses"]}
    dr = max(float(np.abs(r["R"] - np.asarray(js[r["name"]]["R_cw"])).max()) for r in rows)
    dt = max(float(np.abs(r["tvec"] - np.asarray(js[r["name"]]["t"])).max()) for r in rows)
    sha = {l.split("\t")[0]: l.split("\t")[2] for l in open(os.path.join(tdir, "frames_sha256.tsv"), "rb")
           .read().decode().splitlines()}
    copies = [n for n in imgs if not os.path.samefile(os.path.join(tdir, "data", "images", n),
                                                       os.path.join(FRAMES, clip, n))]
    same = len(imgs) - len(copies)
    bad_copies = [n for n in copies if sha256_file(os.path.join(tdir, "data", "images", n)) != sha[n]]
    npts = len(G.read_colmap_points3d(os.path.join(sp, "points3D.txt")))
    cams = G.read_colmap_cameras(os.path.join(sp, "cameras.txt"))
    poses_doc = load_json(os.path.join(tdir, "eval_poses.json"))
    res = {"clip": clip, "images_txt_equals_train_list": names == tr,
           "images_dir_equals_train_list": imgs == sorted(tr),
           "eval_frames_in_training_set": leak, "n_train": len(tr), "n_eval": len(ev),
           "eval_poses_equal_eval_list": [f["name"] for f in poses_doc["frames"]] == ev,
           "train_eval_disjoint_and_complete": (not set(tr) & set(ev)) and len(tr) + len(ev) == len(js),
           "max_abs_R_vs_sfm_json": dr, "max_abs_t_vs_sfm_json": dt, "hard_links": same, "copies": len(copies),
           "copies_with_other_bytes": bad_copies, "n_points": npts, "n_points_prep": info["cloud"]["n_written"],
           "camera": cams[1]}
    ok = (res["images_txt_equals_train_list"] and res["images_dir_equals_train_list"] and not leak
          and res["eval_poses_equal_eval_list"] and res["train_eval_disjoint_and_complete"] and dr < 1e-8
          and dt < 1e-7 and not bad_copies and npts == info["cloud"]["n_written"])
    res["ok"] = bool(ok)
    print(json.dumps(res, indent=1))
    if not ok:
        raise SystemExit(f"{clip}: verify failed")
    return res


# ------------------------------------------------------------------------------------------------------ train

def cmd_train(clip: str, dry_run: bool = False) -> list:
    tdir = twin_dir(clip)
    if not os.path.isfile(os.path.join(tdir, "prep.json")):
        raise SystemExit(f"{clip}: run prep first")
    cmd = brush_command(clip)
    if dry_run:
        print(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        return cmd
    run = os.path.join(tdir, "run")
    for p in (os.path.join(tdir, "train.log"), os.path.join(tdir, "train.json")):
        if os.path.exists(p):
            raise SystemExit(f"{clip}: {rel(p)} exists; outputs are never overwritten")
    if os.path.isdir(run) and os.listdir(run):
        raise SystemExit(f"{clip}: {rel(run)} is not empty")
    have = sha256_file(BRUSH)
    if have != BRUSH_SHA256:
        raise SystemExit(f"Brush binary sha256 {have} is not the first site's v0.3.0 {BRUSH_SHA256}")
    os.makedirs(run, exist_ok=True)
    t0, start = time.time(), time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(tdir, "train.log"), "xb") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=tdir).returncode
    ply = os.path.join(run, f"export_{STEPS}.ply")
    pngs = sorted(f for f in os.listdir(os.path.join(run, f"eval_{STEPS}"))) \
        if os.path.isdir(os.path.join(run, f"eval_{STEPS}")) else []
    rec = {"clip": clip, "command": cmd, "brush_sha256": have, "start": start,
           "end": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1), "exit_code": rc,
           "export_ply": rel(ply) if os.path.isfile(ply) else None,
           "export_ply_sha256": sha256_file(ply) if os.path.isfile(ply) else None,
           "export_ply_bytes": os.path.getsize(ply) if os.path.isfile(ply) else None,
           "brush_eval_pngs": len(pngs), "script_sha256": sha256_file(os.path.abspath(__file__))}
    write_new(os.path.join(tdir, "train.json"), json_bytes(rec))
    print(json.dumps(rec, indent=1))
    if rc != 0 or not os.path.isfile(ply):
        raise SystemExit(f"{clip}: Brush failed (exit {rc}); see {rel(os.path.join(tdir, 'train.log'))}")
    log(f"lockin_twins train: storey {CLIPS[clip]} twin trained (Brush v0.3.0, 30,000 steps, seed 0) in "
        f"{rec['seconds'] / 60:.1f} min, {rel(tdir)}")
    return cmd


# ------------------------------------------------------------------------------------------------------- eval

def gaussian_window(win: int = SSIM_WIN, sigma: float = SSIM_SIGMA) -> np.ndarray:
    x = np.arange(win, dtype=np.float64) - win // 2
    g = np.exp(-x ** 2 / (2.0 * sigma ** 2))
    return g / g.sum()


def ssim(a, b) -> float:
    """SSIM of two HxWxC (or HxW) images in [0, 1] (R8): 3DGS's definition, separable Gaussian, zero padding."""
    from scipy.ndimage import correlate1d
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} vs {b.shape}")
    g = gaussian_window()

    def f(x):
        return correlate1d(correlate1d(x, g, axis=0, mode="constant", cval=0.0), g, axis=1, mode="constant",
                           cval=0.0)
    mu1, mu2 = f(a), f(b)
    s11 = f(a * a) - mu1 * mu1
    s22 = f(b * b) - mu2 * mu2
    s12 = f(a * b) - mu1 * mu2
    c1, c2 = SSIM_K1 ** 2, SSIM_K2 ** 2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s11 + s22 + c2))
    return float(m.mean())


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return None                             # undefined for fewer than 3 pairs or a constant input
    from scipy.stats import spearmanr
    r = spearmanr(a[ok], b[ok]).statistic
    return None if not np.isfinite(r) else float(r)


def stats(v) -> dict | None:
    v = np.asarray(v, np.float64)
    if v.size == 0:
        return None
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "min": float(v.min()),
            "max": float(v.max())}


def read_frame(path: str, sha: str | None):
    """BGR uint8 frame; the bytes must hash to sha (when given)."""
    import cv2
    with open(path, "rb") as f:
        data = f.read()
    if sha is not None and sha256_bytes(data) != sha:
        raise SystemExit(f"frame bytes changed since prep: {os.path.basename(path)}")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot decode {os.path.basename(path)}")
    return img


def reduce_rgb(bgr, wh):
    import cv2
    return np.ascontiguousarray(cv2.resize(bgr, tuple(wh), interpolation=cv2.INTER_AREA)[:, :, ::-1])


def write_png(path: str, rgb_uint8) -> None:
    import cv2
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(rgb_uint8[:, :, ::-1]))
    if not ok:
        raise RuntimeError("png encoding failed")
    write_new(path, buf.tobytes())


def brush_split(G, scene, tdir: str, clip: str, step: int, cam: dict) -> dict | None:
    """Brush's own 1-in-20 split (R6, R10): renderer check on up to 5 PNGs, PSNR/SSIM of all PNGs vs the frames."""
    import cv2
    edir = os.path.join(tdir, "run", f"eval_{step}")
    if not os.path.isdir(edir):
        return None
    rows = {os.path.splitext(r["name"])[0]: r
            for r in G.read_colmap_images(os.path.join(tdir, "data", "sparse", "0", "images.txt"))}
    pngs = sorted(f for f in os.listdir(edir) if f.lower().endswith(".png"))
    chk, ps, ss, missing, png_wh = [], [], [], 0, None
    for k, f in enumerate(pngs):
        r = rows.get(os.path.splitext(f)[0])
        if r is None:
            missing += 1
            continue
        ref = cv2.imread(os.path.join(edir, f), cv2.IMREAD_COLOR)[:, :, ::-1]
        h, w = ref.shape[:2]
        png_wh = [w, h]
        if k < RENDER_CHECK_N:
            img = G.render(scene, r["R"], r["tvec"], cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["width"],
                           cam["height"], out_size=(w, h)).clamp(0, 1).cpu().numpy()
            chk.append(G.psnr(img, ref))
        real = reduce_rgb(read_frame(os.path.join(FRAMES, clip, r["name"]), None), (w, h))
        ps.append(G.psnr(ref, real))
        ss.append(ssim(ref / 255.0, real / 255.0))
    return {"n_png": len(pngs), "n_without_pose": missing, "png_wh": png_wh,
            "renderer_vs_brush_png_psnr_db": stats(chk),
            "note_renderer": "our render vs Brush's PNG of the same camera; ~58.9 dB = 8-bit rounding only",
            "brush_png_vs_frame_psnr_db": stats(ps), "brush_png_vs_frame_ssim": stats(ss),
            "note_split": "Brush's 1-in-20 split of the training set (interpolation reference, never the bar)"}


def cmd_eval(clip: str, device: str | None = None, keep: bool = False, step: int = STEPS,
             limit: int | None = None) -> dict:
    t0 = time.time()
    tdir = twin_dir(clip)
    out = os.path.join(tdir, "twin_eval.json" if limit is None else f"twin_eval_limit{limit}.json")
    if os.path.exists(out):
        raise SystemExit(f"{clip}: {rel(out)} exists; outputs are never overwritten")
    prep = load_json(os.path.join(tdir, "prep.json"))
    poses_path = os.path.join(tdir, "eval_poses.json")
    if sha256_file(poses_path) != prep["sha256"]["eval_poses.json"]:
        raise SystemExit(f"{clip}: eval_poses.json changed since prep")
    doc = load_json(poses_path)
    ply = os.path.join(tdir, "run", f"export_{step}.ply")
    if not os.path.isfile(ply):
        raise SystemExit(f"{clip}: no twin {rel(ply)}; run train first")
    keep_dir = os.path.join(tdir, f"eval_renders_{step}" + ("" if limit is None else f"_limit{limit}"))
    if keep and os.path.exists(keep_dir):
        raise SystemExit(f"{clip}: {rel(keep_dir)} exists")
    import torch
    import gs_render as G
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sp = os.path.join(tdir, "data", "sparse", "0")
    cam = G.read_colmap_cameras(os.path.join(sp, "cameras.txt"))[1]
    W, H = cam["width"], cam["height"]
    ew, eh = doc["eval_wh"]
    if [ew, eh] != list(eval_size(W, H)):
        raise SystemExit("eval size differs from Brush's rule")
    frames = doc["frames"] if limit is None else doc["frames"][:limit]
    scene = G.to_device(G.load_ply(ply), dev)
    rows = []
    for fr in frames:
        real = read_frame(os.path.join(FRAMES, clip, fr["name"]), fr["sha256"])
        if real.shape[:2] != (H, W):
            raise SystemExit(f"{fr['name']}: frame size {real.shape[1]}x{real.shape[0]} is not {W}x{H}")
        ref = reduce_rgb(real, (ew, eh))
        st = {}
        o = G.render(scene, np.asarray(fr["R_wc"]), np.asarray(fr["tvec"]), cam["fx"], cam["fy"], cam["cx"],
                     cam["cy"], W, H, out_size=(ew, eh), return_alpha=True, stats=st)
        img = o["image"].clamp(0, 1).cpu().numpy()
        alpha = o["alpha"].cpu().numpy()
        rows.append({"name": fr["name"], "t_s": fr["t_s"], "psnr_db": G.psnr(img, ref),
                     "ssim": ssim(img, ref / 255.0), "uncovered_share": float((alpha < 0.5).mean()),
                     "nearest_train_dist_sfm": fr["nearest_train_dist_sfm"],
                     "nearest_train_dist_m": fr["nearest_train_dist_m"],
                     "nearest_train_dt_s": fr["nearest_train_dt_s"], "render_s": round(st.get("t_total", 0.0), 4)})
        if keep:
            write_png(os.path.join(keep_dir, os.path.splitext(fr["name"])[0] + ".png"), G.to_uint8(img))
    ps = [r["psnr_db"] for r in rows]
    frame_check = G.frame_evidence(scene, os.path.join(sp, "points3D.txt"), n_sample=FRAME_CHECK_N)
    ident = [r for r in frame_check if r["M"] == np.eye(3, dtype=int).tolist()][0]
    split = brush_split(G, scene, tdir, clip, step, cam)
    del scene
    if dev == "cuda":
        torch.cuda.empty_cache()
    mean = float(np.mean(ps)) if ps else float("nan")
    res = {"format": "lockin-twin-eval/1", "protocol": "lock-in v1 Section 6", "clip": clip,
           "storey": CLIPS[clip], "storey_label": f"{CLIPS[clip]}. kat", "step": step, "device": dev,
           "limit": limit, "eval_wh": [ew, eh], "frame_wh": [W, H], "n_eval": len(rows),
           "psnr_db": stats(ps), "ssim": stats([r["ssim"] for r in rows]),
           "uncovered_share": stats([r["uncovered_share"] for r in rows]),
           "bar": {"rule": "storey mean PSNR over the held-out frames >= 20 dB", "bar_db": BAR_DB,
                   "storey_mean_psnr_db": mean, "pass": bool(mean >= BAR_DB) if ps else None},
           "spearman_psnr_vs_nearest_dist": spearman(ps, [r["nearest_train_dist_sfm"] for r in rows]),
           "spearman_psnr_vs_nearest_dt": spearman(ps, [r["nearest_train_dt_s"] for r in rows]),
           "frame_check": {"n_sample": FRAME_CHECK_N, "identity_median_m_sfm": ident["median_m"],
                           "identity_frac_lt_0.01_sfm": ident["frac_lt_1cm"],
                           "identity_is_best": frame_check[0]["M"] == ident["M"],
                           "next_best_median": frame_check[1]["median_m"] if frame_check[0]["M"] == ident["M"]
                           else frame_check[0]["median_m"]},
           "brush_split": split, "rows": rows, "renders_kept": rel(keep_dir) if keep else None,
           "inputs": {"ply": rel(ply), "ply_sha256": sha256_file(ply), "eval_poses_sha256": sha256_file(poses_path),
                      "prep_sha256": sha256_file(os.path.join(tdir, "prep.json"))},
           "script_sha256": sha256_file(os.path.abspath(__file__)),
           "gs_render_sha256": sha256_file(os.path.join(CMP728, "gs_render.py")),
           "seconds": round(time.time() - t0, 1)}
    write_new(out, json_bytes(res))
    print(json.dumps({k: res[k] for k in ("clip", "n_eval", "psnr_db", "ssim", "bar", "seconds")}, indent=1))
    if limit is None:
        log(f"lockin_twins eval: storey {CLIPS[clip]} twin, {len(rows)} held-out frames, mean PSNR {mean:.2f} dB "
            f"(bar 20 dB {'met' if mean >= BAR_DB else 'not met'}), mean SSIM {res['ssim']['mean']:.3f}, "
            f"{rel(out)}")
        if all(os.path.isfile(os.path.join(twin_dir(c), "twin_eval.json")) for c in CLIPS) \
                and not os.path.exists(SUMMARY):
            cmd_summary()
    return res


# ---------------------------------------------------------------------------------------------------- summary

def summarize(evals: dict) -> dict:
    """evals: {clip: twin_eval dict}. One row per storey and the bar per storey (R9)."""
    rows = []
    for clip in sorted(evals, key=lambda c: CLIPS[c]):
        e = evals[clip]
        rows.append({"storey": CLIPS[clip], "label": f"{CLIPS[clip]}. kat", "clip": clip, "n_eval": e["n_eval"],
                     "psnr_mean_db": e["psnr_db"]["mean"], "psnr_median_db": e["psnr_db"]["median"],
                     "psnr_sd_db": e["psnr_db"]["sd"], "ssim_mean": e["ssim"]["mean"],
                     "uncovered_share_mean": e["uncovered_share"]["mean"],
                     "pass": bool(e["psnr_db"]["mean"] >= BAR_DB)})
    return {"format": "lockin-twins-summary/1", "protocol": "lock-in v1 Section 6",
            "bar": {"rule": "storey mean PSNR over the held-out frames >= 20 dB, each storey by itself",
                    "bar_db": BAR_DB},
            "storeys": rows, "all_pass": all(r["pass"] for r in rows),
            "mean_of_storey_means_psnr_db": float(np.mean([r["psnr_mean_db"] for r in rows])),
            "mean_of_storey_means_ssim": float(np.mean([r["ssim_mean"] for r in rows])),
            "note": "the mean of the storey means is descriptive only; the bar is judged per storey"}


def cmd_summary() -> dict:
    if os.path.exists(SUMMARY):
        raise SystemExit(f"{rel(SUMMARY)} exists; outputs are never overwritten")
    paths_ = {c: os.path.join(twin_dir(c), "twin_eval.json") for c in CLIPS}
    missing = [c for c, p in paths_.items() if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"summary waits for the eval of {missing}")
    evals = {c: load_json(p) for c, p in paths_.items()}
    res = summarize(evals)
    res["inputs"] = {c: {"twin_eval": rel(p), "sha256": sha256_file(p)} for c, p in paths_.items()}
    res["script_sha256"] = sha256_file(os.path.abspath(__file__))
    write_new(SUMMARY, json_bytes(res))
    print(json.dumps({k: res[k] for k in ("storeys", "all_pass", "mean_of_storey_means_psnr_db")}, indent=1))
    log("lockin_twins summary: twin fidelity of the three storeys, "
        + ", ".join(f"{r['storey']}. kat {r['psnr_mean_db']:.2f} dB" for r in res["storeys"])
        + f"; 20 dB bar met on all: {res['all_pass']}; {rel(SUMMARY)}")
    return res


# ------------------------------------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--clip", required=True, choices=[*CLIPS, "all"])
    p.add_argument("--cloud", default="kept2", choices=["kept2", "full"])
    p = sub.add_parser("verify")
    p.add_argument("--clip", required=True, choices=[*CLIPS, "all"])
    p = sub.add_parser("train")
    p.add_argument("--clip", required=True, choices=list(CLIPS))
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("eval")
    p.add_argument("--clip", required=True, choices=list(CLIPS))
    p.add_argument("--device", choices=["cuda", "cpu"], default=None)
    p.add_argument("--keep", action="store_true", help="keep the renders as PNG (never viewed)")
    p.add_argument("--step", type=int, default=STEPS)
    p.add_argument("--limit", type=int, default=None, help="first N held-out frames only (smoke run)")
    sub.add_parser("summary")
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        done = []
        for c in (list(CLIPS) if a.clip == "all" else [a.clip]):
            cmd_prep(c, a.cloud)
            done.append(c)
        info = [load_json(os.path.join(twin_dir(c), "prep.json")) for c in done]
        log("lockin_twins prep: Brush training sets of the 11 Nov storey walks (every 8th registered frame held "
            "out; " + ", ".join(f"{i['storey']}. kat {i['n_train']} train / {i['n_eval']} eval, "
                                f"{i['cloud']['n_written']} points" for i in info) + f"), {rel(TWINS)}")
    elif a.cmd == "verify":
        for c in (list(CLIPS) if a.clip == "all" else [a.clip]):
            cmd_verify(c)
    elif a.cmd == "train":
        cmd_train(a.clip, a.dry_run)
    elif a.cmd == "eval":
        cmd_eval(a.clip, a.device, a.keep, a.step, a.limit)
    else:
        cmd_summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
