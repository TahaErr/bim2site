"""Pose-noise sensitivity of the second site's 11 Nov test (lock-in protocol v1, Section 5; written 20 Dec 2026,
before any result of this analysis).

Protocol docs/superpowers/specs/2026-12-20-lockin-protocol.md, Section 5: each crop's registered camera pose is
perturbed (translation isotropic Gaussian sigma_t, rotation about a random axis by an angle ~ |N(0, sigma_r)|), the
target element's box re-projected with the code of the test selection and the P0 window re-cut from the same frame; the
label is unchanged. Levels (sigma_t, sigma_r) = (0, 0), (0.05 m, 0.5 deg), (0.10 m, 1 deg), (0.25 m, 2.5 deg),
(0.50 m, 5 deg); one draw per crop and level, seed 0. Models: the seed-0 DINO and JEPA heads of the ten arms (window)
and the VLM of the Isaac Sim varied-light arm (window). Outcomes: balanced accuracy per level and model (with the
scorer's macro F1) and the share of crops whose window IoU with the original is below 0.5. Precedent: the first site's
localisation dose-response, scripts/cmp728/noise_sweep.py (read, not imported: it pulls in the first site's data).

  cut --level K|all                    lockin/posenoise/L<K>/crops/<code>.jpg + rows.json (CPU; reads the real frames)
  predict --level K|all --family F     lockin/posenoise/L<K>/pred3_<F>.json, F = dino, jepa or vlm (GPU, main session)
  geometry                             lockin/posenoise/geometry_s123.json: the window geometry per level (CPU)
  score [--allow-missing]              lockin/posenoise_s123.json: metrics per level and model, geometry, checks

  PYTHONIOENCODING=utf-8 KMP_DUPLICATE_LIB_OK=TRUE python -B scripts/samedata/lockin_posenoise.py cut --level all

Rulings (the protocol is silent on these; each is stated here)
  - Test set: the window variant of the three storeys (realtest/bim_s1, bim_s2, bim_s3; 200 crops each). Each storey's
    plan and registration are those its rows.json names (plan, registration tag), read as robot_tours.load_storey and
    realtest_loc.cmd_select read them (the first tag whose trajectory holds the frame gives the pose).
  - Draws: common random numbers across the levels, as the precedent (noise_sweep: 'the same draws, scaled'). One
    standard draw per crop from numpy default_rng(0), the 600 crop codes in sorted order: eps ~ N(0, I3), an axis
    a / |a| with a ~ N(0, I3) (uniform on the sphere) and z ~ N(0, 1). Level (sigma_t, sigma_r) uses the translation
    sigma_t * eps and the rotation angle sigma_r * |z| about that axis. So each crop has one draw per level, seed 0, and
    the levels differ only in size, which makes the dose-response paired. The draws do not depend on the level asked.
  - Translation: isotropic in 3-D (plan x, plan y and the camera height), sigma_t per axis, metres.
  - Rotation: the camera turns about its own centre in the world frame, R_wc' = R_wc Rot(axis, angle)^T (with an
    isotropic axis the camera-frame reading has the same distribution). R_wc' is written back as yaw, pitch and roll by
    the exact inverse of croprule.cam_matrix (round trip checked to 1e-9), so the projection runs through the very calls
    of the test selection: realtest_loc.targets (cam_matrix, croprule.silhouette_points at croprule.Z_LEVELS from
    C = (x, y, camera height)) and realtest_loc.cmd_select (croprule.window_of on the frame size; the crop is the window
    clipped to the frame, JPEG quality 95). At level 0 the stored pose is used untouched.
  - Level 0 must give back the test: every window equal to the stored one, every crop byte-identical to the test crop
    (sha256), the element the first target of realtest_loc.targets at the stored pose with the same silhouette edges,
    IoU 1 and true box share 1. 'cut' refuses otherwise and keeps nothing. Levels 1-4 are cut only after level 0 passed.
  - An element that leaves the frame: (a) a silhouette sample less than 0.05 m in front of the camera
    (croprule.silhouette_points gives None): status 'behind_camera'; (b) the element's projected silhouette box
    (croprule.item_box) has no area inside the frame: status 'out_of_frame'. No crop is cut; the row stays in rows.json
    with path null and IoU 0. In scoring such a crop counts as a wrong answer for every model: a miss for its true class
    in accuracy, recall and balanced accuracy, and a false negative only in macro F1 (no class gets a false positive;
    the confusion matrix gets a fourth column 'no answer'). A partly visible element is cut and scored as usual.
  - A crop the VLM processor refuses (ValueError, e.g. an extreme aspect ratio) is listed under model_error in the
    prediction file and scored like a crop without a window. DINO resizes every crop and arm5.embed_jepa states the
    channel axis, so the heads read any crop.
  - IoU with the original: on the windows as cut, i.e. clipped to the frame (the frame pixels the two crops hold); the
    IoU of the unclipped windows is written next to it. The protocol's share below 0.5 is over all 600 crops (main) and
    over the scored crops. true_box_share (noise_sweep's geometry outcome): the share of the element's level-0
    silhouette box, clipped to the frame, inside the clipped window (the column or wall box, also on storey 3 where the
    stored 'box' is the starter bars).
  - Descriptive, beyond the protocol: per crop whether realtest_loc.targets would still select the element from the
    perturbed pose (1.5-12 m, in view, unoccluded in plan) and whether it is still the nearest target; a strict reading
    that also scores the not-selected crops as wrong; the balanced-accuracy difference to level 0 with a paired crop
    bootstrap (2,000 resamples, seed 0, the same draws for both levels); the level-0 predictions against the stored test
    predictions (argmax agreement, largest probability difference: the GPU run-to-run floor).
  - Models: arm5.head_dir(arm, family, '') (seed 0, window) for the ten arms through arm5.embed, and
    arms/isaac_varied/models/seed0_bal3 through arm3_vlm's calls (patch, load_processor, answer_ids, load_for_predict,
    make_batch in batches of 8, softmax over the three answers' first tokens).
  - Labels: the last answer per crop (realtest_score3.labels_of); dokulmus, kalipta and filiz scored, belirsiz and
    hatali left out. Metrics: realtest_score3.metrics and boot_bacc, imported read-only.
  - 'score' needs all 15 prediction files (3 families x 5 levels) unless --allow-missing, which lists the missing ones.
Nothing is overwritten (new files only, 'xb'); a level is built in L<K>.partial-<pid> and renamed when complete. No
image is ever viewed: code reads the frames' bytes to cut, hash and compare them, and only numbers leave the pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))
sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))

import croprule as CR  # noqa: E402  (frozen; read-only)
import realtest_loc as RL  # noqa: E402  (read-only)
import realtest_score3 as S  # noqa: E402  (frozen scorer; read-only)

PROTOCOL = "docs/superpowers/specs/2026-12-20-lockin-protocol.md"
LEVELS = ((0.0, 0.0), (0.05, 0.5), (0.10, 1.0), (0.25, 2.5), (0.50, 5.0))    # (sigma_t in m, sigma_r in deg)
TESTS = ("bim_s1", "bim_s2", "bim_s3")
FAMILIES = ("dino", "jepa", "vlm")
CLASSES = tuple(S.CLASSES)
SEED, JPEG_QUALITY, IOU_BAR, BATCH_VLM = 0, 95, 0.5, 8
VLM_ARM = "isaac_varied"
NO_CROP = ("behind_camera", "out_of_frame")
TEST = RL.TEST
FRAMES = RL.FRAMES
LOCKIN = os.path.join(REPO, "work", "out", "samedata", "lockin")
OUT = os.path.join(LOCKIN, "posenoise")
SCORE_OUT = os.path.join(LOCKIN, "posenoise_s123.json")
LOG = True                                       # tests switch the LOG.md line off
assert JPEG_QUALITY == RL.JPEG_QUALITY


# ----------------------------------------------------------------------------------------------- small helpers
def write_new(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as fh:
        fh.write((json.dumps(obj, indent=1) + "\n").encode("utf-8"))


def load_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return sha256_bytes(fh.read())


def level_dir(level: int) -> str:
    return os.path.join(OUT, f"L{level}")


def log(text: str) -> None:
    if LOG and os.path.abspath(OUT) == os.path.abspath(os.path.join(LOCKIN, "posenoise")):
        import paths
        paths.log_line(text)


def levels_of(arg: str) -> list:
    if arg == "all":
        return list(range(len(LEVELS)))
    k = int(arg)
    if not 0 <= k < len(LEVELS):
        raise SystemExit(f"--level must be 0-{len(LEVELS) - 1} or all")
    return [k]


# ----------------------------------------------------------------------------------------------- pose noise
def draws(codes) -> dict:
    """{code: (eps (3,), axis (3,), z)}: one standard draw per crop, default_rng(SEED), codes in sorted order."""
    rng = np.random.default_rng(SEED)
    out = {}
    for c in sorted(codes):
        eps = rng.standard_normal(3)
        a = rng.standard_normal(3)
        z = float(rng.standard_normal())
        out[c] = (eps, a / np.linalg.norm(a), z)
    return out


def offsets(draw, level: int):
    """(translation (3,) in m, rotation axis (3,), rotation angle in deg) of a draw at a level (common draws,
    scaled)."""
    sig_t, sig_r = LEVELS[level]
    eps, axis, z = draw
    return sig_t * np.asarray(eps, float), np.asarray(axis, float), sig_r * abs(float(z))


def rodrigues(axis, angle: float) -> np.ndarray:
    """Rotation matrix of `angle` radians about `axis` (right hand)."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def angles_of(Rwc: np.ndarray):
    """(yaw, pitch, roll) in radians with croprule.cam_matrix(yaw, pitch, roll) == Rwc: its exact inverse."""
    fwd = np.asarray(Rwc[2], float)
    pitch = math.asin(max(-1.0, min(1.0, -float(fwd[2]))))
    yaw = math.atan2(float(fwd[1]), float(fwd[0]))
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    n = float(np.linalg.norm(right))
    if n < 1e-9:
        raise ValueError("the camera looks straight up or down: yaw and roll are not defined")
    right = right / n
    down = np.cross(fwd, right)
    roll = math.atan2(float(np.dot(Rwc[0], down)), float(np.dot(Rwc[0], right)))
    return yaw, pitch, roll


def cam_of(t: dict) -> np.ndarray:
    return CR.cam_matrix(math.radians(t["yaw_deg"]), math.radians(t["pitch_deg"]), math.radians(t["roll_deg"]))


def perturb_pose(t: dict, h: float, dt, axis, angle_deg: float):
    """(trajectory entry, camera height) of the pose moved by dt (x, y, z in m) and turned by angle_deg about axis.
    With dt = 0 and angle 0 the stored values come back bit for bit."""
    out = dict(t)
    out["x"] = t["x"] + float(dt[0])
    out["y"] = t["y"] + float(dt[1])
    if angle_deg != 0.0:
        Rp = cam_of(t) @ rodrigues(axis, math.radians(angle_deg)).T
        yaw, pitch, roll = angles_of(Rp)
        out.update(yaw_deg=math.degrees(yaw), pitch_deg=math.degrees(pitch), roll_deg=math.degrees(roll))
        err = float(np.abs(cam_of(out) - Rp).max())
        if err > 1e-9:
            raise RuntimeError(f"yaw/pitch/roll round trip off by {err:g}")
    return out, h + float(dt[2])


# ----------------------------------------------------------------------------------------------- geometry
def clip_box(b, wh) -> list:
    return [max(float(b[0]), 0.0), max(float(b[1]), 0.0), min(float(b[2]), float(wh[0])),
            min(float(b[3]), float(wh[1]))]


def area(b) -> float:
    return max(float(b[2]) - float(b[0]), 0.0) * max(float(b[3]) - float(b[1]), 0.0)


def inter(a, b) -> list:
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def window_iou(a, b) -> float:
    """IoU of two [x0, y0, x1, y1) windows (as noise_sweep.window_iou)."""
    i = area(inter([float(v) for v in a], [float(v) for v in b]))
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def element_view(t: dict, h: float, cam, e: dict, wh) -> dict:
    """One element seen from one pose with the calls of realtest_loc.targets (cam_matrix; silhouette_points at
    croprule.Z_LEVELS from C = (x, y, h)) and the window of realtest_loc.cmd_select (croprule.window_of, frame size)."""
    C = np.array([t["x"] + 0.0, t["y"] + 0.0, h])
    Rm = cam_of(t)
    K = np.asarray(e["corners"], float)
    sp = CR.silhouette_points(K, K.mean(0), C, Rm, cam)
    if sp is None:
        return {"status": "behind_camera"}
    L, R = sp
    box = [float(v) for v in CR.item_box(L, R)[:4]]
    xs = np.r_[L[:, 0], R[:, 0]]
    mid = 0.5 * (L[len(L) // 2] + R[len(R) // 2])
    in_view = not (xs.min() < 0 or xs.max() > cam.width or not 0 <= mid[1] <= cam.height)
    win = [int(v) for v in CR.window_of(L, R, int(wh[0]), int(wh[1]))]
    inside = area(clip_box(box, wh))
    return {"status": "ok" if inside > 0 else "out_of_frame", "L": L, "R": R, "box": box, "window": win,
            "in_view_rule": bool(in_view), "box_in_frame_share": inside / area(box) if area(box) > 0 else 0.0}


def cut_bytes(img, win):
    """(JPEG bytes, [w, h]) of the test crop of a window: the window clipped to the frame, quality 95 (cmd_select)."""
    import cv2
    h, w = img.shape[:2]
    a0, b0, a1, b1 = max(0, win[0]), max(0, win[1]), min(w, win[2]), min(h, win[3])
    if a1 <= a0 or b1 <= b0:
        raise ValueError(f"window {win} holds no pixel of the frame")
    ok, buf = cv2.imencode(".jpg", img[b0:b1, a0:a1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes(), [a1 - a0, b1 - b0]


# ----------------------------------------------------------------------------------------------- test geometry
def storey_ctx(test: str):
    """(rows.json head, {clip: [(tag, reg, cam, els, {frame: pose})]}) through realtest_loc.load_view with the plan
    and registration tags that the test's rows.json names, in tag order."""
    head = load_json(os.path.join(TEST, test, "rows.json"))
    plan = head["plan"]
    tags = ["" if t == "register_sfm" else t for t in str(head["registration"]).split(",")]
    views = {}
    for clip in sorted({r["clip"] for r in head["rows"]}):
        for tg in tags:
            if os.path.exists(RL.reg_path(clip, plan, tg)):
                reg, cam, els = RL.load_view(clip, plan, tg)
                views.setdefault(clip, []).append((tg, reg, cam, els, {t["name"]: t for t in reg["trajectory"]}))
    return head, views


def pose_of(views: dict, row: dict):
    """(tag, pose, camera height, camera, elements, element) of a test row: the first tag holding its frame."""
    for tg, reg, cam, els, traj in views.get(row["clip"], []):
        if row["frame"] in traj:
            el = [e for e in els if e["guid"] == row["element"]]
            if len(el) != 1:
                raise SystemExit(f"{row['code']}: element found {len(el)} times in the plan elements")
            return tg, traj[row["frame"]], float(reg["cam_h_m"]), cam, els, el[0]
    raise SystemExit(f"{row['code']}: no registered pose for its frame")


def cut_row(test: str, r: dict, views: dict, draw, level: int, tmp: str, out: str) -> dict:
    import cv2
    tg, t, h, cam, els, e = pose_of(views, r)
    img = cv2.imread(os.path.join(FRAMES, r["clip"], r["frame"]), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"{r['code']}: frame not readable")
    wh = [int(img.shape[1]), int(img.shape[0])]
    if wh != [int(v) for v in r["frame_wh"]] or wh != [cam.width, cam.height]:
        raise SystemExit(f"{r['code']}: frame size {wh} differs from the row or the camera")
    dt, axis, ang = offsets(draw, level)
    t2, h2 = perturb_pose(t, h, dt, axis, ang) if level else (t, h)
    v = element_view(t2, h2, cam, e, wh)
    v0 = element_view(t, h, cam, e, wh)
    tgs = RL.targets(t2, h2, cam, els)
    first = bool(tgs) and tgs[0][1]["guid"] == e["guid"]
    row = {"code": r["code"], "test": test, "storey": r["storey"], "clip": r["clip"], "frame": r["frame"],
           "element": r["element"], "type": r["type"], "class": r["class"], "distance_m": r["distance_m"],
           "frame_wh": wh, "registration": tg, "level": level, "dt_m": [float(x) for x in dt],
           "rot_axis": [float(x) for x in axis], "rot_deg": float(ang),
           "pose": {"x": t2["x"], "y": t2["y"], "h": h2, "yaw_deg": t2["yaw_deg"], "pitch_deg": t2["pitch_deg"],
                    "roll_deg": t2["roll_deg"]},
           "status": v["status"], "window": v.get("window"), "window_original": list(r["window"]),
           "in_view_rule": v.get("in_view_rule", False), "box_in_frame_share": v.get("box_in_frame_share"),
           "selected_from_pose": any(x[1]["guid"] == e["guid"] for x in tgs), "first_target": first,
           "lr_equal_targets": (bool(np.array_equal(tgs[0][2], v["L"]) and np.array_equal(tgs[0][3], v["R"]))
                                if first and "L" in v else None),
           "iou_with_original": 0.0, "iou_unclipped": None, "true_box_share": 0.0, "crop_wh": None, "path": None,
           "sha256": None}
    if v.get("window") is not None:
        row["iou_unclipped"] = window_iou(v["window"], r["window"])
    if v["status"] == "ok":
        jpg, cwh = cut_bytes(img, v["window"])
        with open(os.path.join(tmp, "crops", r["code"] + ".jpg"), "xb") as fh:
            fh.write(jpg)
        wk, w0 = clip_box(v["window"], wh), clip_box(r["window"], wh)
        b0 = clip_box(v0["box"], wh)
        row.update(iou_with_original=window_iou(wk, w0), true_box_share=area(inter(b0, wk)) / area(b0),
                   crop_wh=cwh, path=os.path.join(out, "crops", r["code"] + ".jpg").replace("\\", "/"),
                   sha256=sha256_bytes(jpg))
        if level == 0:
            row["same_as_test_crop"] = row["sha256"] == sha256_file(r["path"])
    return row


def level0_failures(rows: list) -> dict:
    """Counts of level-0 rows that do not give back the test (all must be 0)."""
    return {"not_ok": sum(r["status"] != "ok" for r in rows),
            "window_differs": sum(r["window"] != r["window_original"] for r in rows),
            "bytes_differ": sum(not r.get("same_as_test_crop", False) for r in rows),
            "not_first_target": sum(not r["first_target"] for r in rows),
            "edges_differ": sum(r["lr_equal_targets"] is not True for r in rows),
            "iou_not_1": sum(r["iou_with_original"] != 1.0 for r in rows),
            "true_box_share_not_1": sum(r["true_box_share"] != 1.0 for r in rows)}


def cut_level(level: int, limit: int | None = None) -> dict:
    """Cut one level into L<level>/ (built in L<level>.partial-<pid>, renamed when complete)."""
    out = level_dir(level)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    if level > 0:
        p0 = os.path.join(level_dir(0), "rows.json")
        if not os.path.exists(p0) or load_json(p0).get("level0_checks") != "passed":
            raise SystemExit("level 0 must be cut and pass its checks first")
    sig_t, sig_r = LEVELS[level]
    t0 = time.time()
    ctxs = {test: storey_ctx(test) for test in TESTS}
    codes = [r["code"] for test in TESTS for r in ctxs[test][0]["rows"]]
    if len(set(codes)) != len(codes):
        raise SystemExit("crop codes repeat across the storeys")
    D = draws(codes)
    tmp = f"{out}.partial-{os.getpid()}"
    os.makedirs(os.path.join(tmp, "crops"))
    try:
        rows, src = [], {}
        for test in TESTS:
            head, views = ctxs[test]
            src[test] = {"rows_sha256": sha256_file(os.path.join(TEST, test, "rows.json")), "plan": head["plan"],
                         "registration": head["registration"], "rows": len(head["rows"])}
            for r in head["rows"][:limit]:
                rows.append(cut_row(test, r, views, D[r["code"]], level, tmp, out))
        checks = None
        if level == 0:
            fails = level0_failures(rows)
            if any(fails.values()):
                raise SystemExit(f"level 0 does not give back the test: {fails}")
            checks = "passed"
        st = Counter(r["status"] for r in rows)
        counts = {"rows": len(rows), **{s: st.get(s, 0) for s in ("ok",) + NO_CROP},
                  "iou_below_0.5": sum(r["iou_with_original"] < IOU_BAR for r in rows),
                  "not_in_view_rule": sum(not r["in_view_rule"] for r in rows),
                  "not_selected_from_pose": sum(not r["selected_from_pose"] for r in rows),
                  "not_first_target": sum(not r["first_target"] for r in rows)}
        write_new(os.path.join(tmp, "rows.json"), {
            "format": "lockin-posenoise-rows/1", "protocol": PROTOCOL, "section": 5, "level": level,
            "sigma_t_m": sig_t, "sigma_r_deg": sig_r, "seed": SEED,
            "draws": "common random numbers: per crop eps ~ N(0, I3), axis uniform on the sphere, z ~ N(0, 1) from "
                     "default_rng(0) over the sorted codes; translation sigma_t * eps (x, y, camera height), rotation "
                     "sigma_r * |z| deg about the axis, camera turned about its centre in the world frame",
            "jpeg_quality": JPEG_QUALITY, "tests": src, "limit": limit, "code_sha256": sha256_file(__file__),
            "level0_checks": checks, "counts": counts, "seconds": round(time.time() - t0, 1), "rows": rows})
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"level {level} (sigma_t {sig_t} m, sigma_r {sig_r} deg): {counts}, {time.time() - t0:.0f} s; {out}",
          flush=True)
    return counts


def cmd_cut(levels: list) -> None:
    done = {}
    for k in levels:
        done[k] = cut_level(k)
    log(f"samedata lockin posenoise: cut levels {','.join(map(str, levels))} (protocol v1 Section 5); "
        + "; ".join(f"L{k}: {c['ok']}/{c['rows']} crops, IoU<0.5 {c['iou_below_0.5']}" for k, c in done.items())
        + f"; {OUT}")


# ----------------------------------------------------------------------------------------------- predict (GPU)
def _gpu_ready() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        return False
    import torch
    return bool(torch.cuda.is_available())


def _arms() -> tuple:
    import arm_train as A
    return tuple(A.ARMS)


def _embed(family: str, paths: list):
    import arm5 as A5
    return A5.embed(family, paths)


def _load_head(arm: str, family: str):
    import joblib
    import arm5 as A5
    path = os.path.join(A5.head_dir(arm, family, ""), "head.joblib")
    return joblib.load(path), path


def _vlm_session():
    """(run_batch, record) for the VLM of VLM_ARM with arm3_vlm's calls; run_batch(paths) -> [[p0, p1, p2], ...]."""
    import torch
    import arm3_vlm as V
    import arm_train as A
    V.patch()
    proc = V.L.load_processor()
    ids = V.answer_ids(proc.tokenizer)
    adapter = os.path.join(A.arm_dir(V.F.PLAN, VLM_ARM), "models", V.model_name(""))
    model = V.L.load_for_predict(adapter)
    model.eval()

    def run_batch(paths: list) -> list:
        b = V.L.make_batch(proc, paths)
        with torch.no_grad():
            try:
                logits = model(**b, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**b).logits[:, -1, :]
            lp = torch.log_softmax(logits.float(), dim=-1)[:, ids]
            return torch.softmax(lp, dim=-1).cpu().tolist()

    rec = {"arm": VLM_ARM, "model": V.model_name(""), "adapter": adapter.replace("\\", "/"),
           "adapter_sha256": sha256_file(os.path.join(adapter, "adapter_model.safetensors"))}
    return run_batch, rec


def vlm_batches(paths: list, run_batch, size: int = BATCH_VLM):
    """({path: probabilities}, [failed paths]) in batches of `size`; a batch that raises ValueError (the processor
    refusing an input) is retried crop by crop and a crop refused alone is returned as failed."""
    out, failed = {}, []
    for s in range(0, len(paths), size):
        chunk = paths[s:s + size]
        try:
            out.update(zip(chunk, run_batch(chunk)))
        except ValueError:
            for p in chunk:
                try:
                    out[p] = run_batch([p])[0]
                except ValueError:
                    failed.append(p)
    return out, failed


def cmd_predict(levels: list, family: str) -> list:
    if not _gpu_ready():
        raise SystemExit("predict needs the GPU (arm5.embed and p2_lora are CUDA-only): the main session runs it")
    todo = []
    for k in levels:
        rp = os.path.join(level_dir(k), "rows.json")
        if not os.path.exists(rp):
            raise SystemExit(f"level {k} is not cut")
        name = os.path.join(level_dir(k), f"pred3_{family}.json")
        if os.path.exists(name):
            print(f"{name} exists, left as it is")
            continue
        todo.append((k, name, rp, load_json(rp)))
    if not todo:
        return []
    t0 = time.time()
    results = {}
    if family == "vlm":
        run_batch, rec = _vlm_session()
        for k, name, rp, js in todo:
            ok = [r for r in js["rows"] if r["status"] == "ok"]
            probs, failed = vlm_batches([r["path"] for r in ok], run_batch)
            pred = {VLM_ARM: {r["code"]: [round(float(v), 5) for v in probs[r["path"]]] for r in ok
                              if r["path"] in probs}}
            err = sorted(r["code"] for r in ok if r["path"] in failed)
            results[k] = (pred, err, {"model": rec})
    else:
        sel = {k: [r for r in js["rows"] if r["status"] == "ok"] for k, _, _, js in todo}
        allp = [r["path"] for k, *_ in todo for r in sel[k]]
        X = _embed(family, allp) if allp else np.zeros((0, 1))
        heads, s = {}, 0
        for arm in _arms():
            heads[arm] = _load_head(arm, family)
        for k, *_ in todo:
            Xk = X[s:s + len(sel[k])]
            s += len(sel[k])
            pred = {}
            for arm, (clf, _) in heads.items():
                if len(Xk) == 0:
                    pred[arm] = {}
                    continue
                P = clf.predict_proba(Xk)
                order = [list(clf.classes_).index(c) for c in range(len(CLASSES))]
                pred[arm] = {r["code"]: [round(float(v), 5) for v in P[i, order]] for i, r in enumerate(sel[k])}
            rec = {"heads": {arm: {"path": p.replace("\\", "/"), "sha256": sha256_file(p)}
                             for arm, (_, p) in heads.items()}}
            results[k] = (pred, [], rec)
    written = []
    for k, name, rp, js in todo:
        pred, err, rec = results[k]
        write_new(name, {"family": family, "variant": "window", "level": k, "sigma_t_m": LEVELS[k][0],
                         "sigma_r_deg": LEVELS[k][1], "classes": list(CLASSES), "rows_sha256": sha256_file(rp),
                         "no_crop": sorted(r["code"] for r in js["rows"] if r["status"] != "ok"),
                         "model_error": err, "code_sha256": sha256_file(__file__), **rec, "pred": pred})
        written.append(name)
        print(f"predict {family} level {k}: {len(pred)} models, {len(next(iter(pred.values()), {}))} crops, "
              f"{len(err)} refused by the model; {name}", flush=True)
    log(f"samedata lockin posenoise: predict {family} levels {','.join(str(k) for k, *_ in todo)} "
        f"({time.time() - t0:.0f} s); {OUT}")
    return written


# ----------------------------------------------------------------------------------------------- score
def labels() -> dict:
    """{code: (test, class index)} of the scored crops: the last answer, the scorer's three classes."""
    out = {}
    for test in TESTS:
        for code, v in S.labels_of(os.path.join(TEST, test)).items():
            if v in CLASSES:
                out[code] = (test, CLASSES.index(v))
    return out


def label_counts() -> dict:
    """Answers per test as the scorer counts them (scored classes, belirsiz, hatali)."""
    counts = {}
    for t in TESTS:
        lab = S.labels_of(os.path.join(TEST, t))
        counts[t] = {c: sum(v == c for v in lab.values()) for c in CLASSES + ("belirsiz", "hatali")}
        counts[t]["hatali"] += sum(v == "hatalı" for v in lab.values())
    return counts


def metrics_abstain(y, p, abstain) -> tuple:
    """(the scorer's metrics with a crop without an answer counted wrong, p with those crops set to a wrong class).
    Accuracy, recall and balanced accuracy come from realtest_score3.metrics on that p (any wrong class gives the
    same values); macro F1 and the confusion matrix keep the no-answer crops in a fourth column, so they are false
    negatives of their true class and false positives of none (the scorer's F1 formula otherwise)."""
    y = np.asarray(y, int)
    ab = np.asarray(abstain, bool)
    p = np.where(ab, (y + 1) % len(CLASSES), np.asarray(p, int))
    m = S.metrics(y, p)
    nc = len(CLASSES)
    conf = np.zeros((nc, nc + 1), int)
    np.add.at(conf, (y[~ab], p[~ab]), 1)
    np.add.at(conf, (y[ab], np.full(int(ab.sum()), nc)), 1)
    f1 = []
    for c in [c for c in range(nc) if (y == c).any()]:
        tp, fp, fn = conf[c, c], conf[:, c].sum() - conf[c, c], conf[c].sum() - conf[c, c]
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    macro = round(float(np.mean(f1)), 4) if f1 else None
    if not ab.any() and macro != m["macro_f1"]:
        raise RuntimeError("macro F1 differs from the scorer's with no abstention")
    m.update(macro_f1=macro, confusion=conf.tolist(), no_answer=int(ab.sum()))
    return m, p


def _bacc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([float((p[y == c] == c).mean()) for c in range(len(CLASSES)) if (y == c).any()]))


def paired_diff(y, pa, pb) -> dict:
    """Balanced accuracy of pa minus that of pb with a 95 % interval from S.BOOT paired crop resamples (seed S.SEED,
    the same indices for both), and the share of draws <= 0."""
    y, pa, pb = (np.asarray(v, int) for v in (y, pa, pb))
    rng = np.random.default_rng(S.SEED)
    v = []
    for _ in range(S.BOOT):
        i = rng.integers(0, len(y), len(y))
        v.append(_bacc(y[i], pa[i]) - _bacc(y[i], pb[i]))
    v = np.asarray(v)
    return {"difference": round(_bacc(y, pa) - _bacc(y, pb), 4),
            "ci": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
            "share_draws_le_0": round(float((v <= 1e-12).mean()), 4)}


def geometry_summary(rows: list) -> dict:
    if not rows:
        return {"n": 0}
    iou = np.array([r["iou_with_original"] for r in rows], float)
    tbs = np.array([r["true_box_share"] for r in rows], float)
    dtn = np.array([float(np.linalg.norm(r["dt_m"])) for r in rows])
    rot = np.array([r["rot_deg"] for r in rows], float)
    st = Counter(r["status"] for r in rows)
    return {"n": len(rows), "share_iou_below_0.5": round(float((iou < IOU_BAR).mean()), 4),
            "iou_mean": round(float(iou.mean()), 4), "iou_median": round(float(np.median(iou)), 4),
            "iou_p10": round(float(np.percentile(iou, 10)), 4), "iou_min": round(float(iou.min()), 4),
            "true_box_share_mean": round(float(tbs.mean()), 4),
            "share_true_box_below_1": round(float((tbs < 1.0).mean()), 4),
            "share_true_box_below_0.5": round(float((tbs < 0.5).mean()), 4),
            "status": {s: st.get(s, 0) for s in ("ok",) + NO_CROP},
            "not_in_view_rule": sum(not r["in_view_rule"] for r in rows),
            "not_selected_from_pose": sum(not r["selected_from_pose"] for r in rows),
            "not_first_target": sum(not r["first_target"] for r in rows),
            "translation_m_mean": round(float(dtn.mean()), 4), "translation_m_median": round(float(np.median(dtn)), 4),
            "rotation_deg_mean": round(float(rot.mean()), 4), "rotation_deg_median": round(float(np.median(rot)), 4)}


def load_levels() -> dict:
    out = {}
    for k in range(len(LEVELS)):
        p = os.path.join(level_dir(k), "rows.json")
        if os.path.exists(p):
            out[k] = (load_json(p), sha256_file(p))
    return out


def geometry_all(levels: dict, lab: dict) -> dict:
    res = {}
    for k, (js, _) in levels.items():
        rows = js["rows"]
        res[str(k)] = {"sigma_t_m": LEVELS[k][0], "sigma_r_deg": LEVELS[k][1], "all": geometry_summary(rows),
                       "scored": geometry_summary([r for r in rows if r["code"] in lab]),
                       "per_storey": {t: geometry_summary([r for r in rows if r["test"] == t]) for t in TESTS}}
    return res


def cmd_geometry() -> str:
    name = os.path.join(OUT, "geometry_s123.json")
    if os.path.exists(name):
        raise SystemExit(f"{name} exists")
    levels = load_levels()
    if not levels:
        raise SystemExit("no level is cut")
    lab = labels()
    res = {"format": "lockin-posenoise-geometry/1", "protocol": PROTOCOL, "section": 5, "scored_crops": len(lab),
           "levels_sha256": {str(k): s for k, (_, s) in levels.items()}, "code_sha256": sha256_file(__file__),
           "geometry": geometry_all(levels, lab)}
    write_new(name, res)
    for k, g in res["geometry"].items():
        a = g["all"]
        print(f"L{k}: IoU<0.5 {a['share_iou_below_0.5']}, IoU median {a['iou_median']}, no crop "
              f"{a['status']['behind_camera'] + a['status']['out_of_frame']}, "
              f"not selected {a['not_selected_from_pose']}")
    return name


def level0_vs_test(family: str, pred: dict) -> dict:
    """Level-0 predictions against the stored test predictions (the same crops, byte for byte)."""
    stored = {}
    for test in TESTS:
        f = os.path.join(TEST, test, f"pred3_{family}.json")
        if os.path.exists(f):
            for arm, pc in load_json(f)["pred"].items():
                stored.setdefault(arm, {}).update(pc)
    out = {}
    for arm, pc in pred.items():
        codes = sorted(c for c in pc if c in stored.get(arm, {}))
        if not codes:
            out[arm] = {"n": 0}
            continue
        a = np.array([pc[c] for c in codes], float)
        b = np.array([stored[arm][c] for c in codes], float)
        out[arm] = {"n": len(codes), "argmax_agreement": round(float((a.argmax(1) == b.argmax(1)).mean()), 4),
                    "max_abs_probability_difference": round(float(np.abs(a - b).max()), 5)}
    return out


def score(allow_missing: bool = False) -> dict:
    lab = labels()
    levels = load_levels()
    if not levels:
        raise SystemExit("no level is cut")
    missing, preds = [], {}
    for fam in FAMILIES:
        for k in range(len(LEVELS)):
            f = os.path.join(level_dir(k), f"pred3_{fam}.json")
            if k not in levels or not os.path.exists(f):
                missing.append(os.path.relpath(f, LOCKIN).replace("\\", "/"))
                continue
            js = load_json(f)
            if tuple(js["classes"]) != CLASSES or js["rows_sha256"] != levels[k][1]:
                raise SystemExit(f"{f}: classes or rows.json hash do not match")
            preds[(fam, k)] = (js, sha256_file(f))
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} prediction files missing (use --allow-missing): {missing}")
    models, table_bacc, table_f1, base = [], {}, {}, {}
    for (fam, k), (js, _) in sorted(preds.items(), key=lambda kv: (FAMILIES.index(kv[0][0]), kv[0][1])):
        rows = {r["code"]: r for r in levels[k][0]["rows"]}
        codes = sorted(c for c in lab if c in rows)
        y = np.array([lab[c][1] for c in codes], int)
        err = set(js.get("model_error", []))
        for arm, pc in js["pred"].items():
            p, ab = np.zeros(len(codes), int), np.zeros(len(codes), bool)
            for i, c in enumerate(codes):
                if rows[c]["status"] != "ok" or c in err:
                    ab[i] = True
                elif c in pc:
                    p[i] = int(np.argmax(pc[c]))
                else:
                    raise SystemExit(f"{fam} {arm} level {k}: no prediction for a cut crop ({c})")
            m, pw = metrics_abstain(y, p, ab)
            m["balanced_accuracy_ci"] = S.boot_bacc(y, pw)
            per = {}
            for t in TESTS:
                sel = np.array([lab[c][0] == t for c in codes], bool)
                if sel.any():
                    per[t] = metrics_abstain(y[sel], p[sel], ab[sel])[0]
            strict_ab = ab | np.array([not rows[c]["selected_from_pose"] for c in codes], bool)
            ms = metrics_abstain(y, p, strict_ab)[0]
            rec = {"level": k, "sigma_t_m": LEVELS[k][0], "sigma_r_deg": LEVELS[k][1], "family": fam, "arm": arm,
                   **m, "per_storey": per,
                   "strict": {"no_answer": ms["no_answer"], "balanced_accuracy": ms["balanced_accuracy"],
                              "macro_f1": ms["macro_f1"]}}
            key = f"{fam}/{arm}"
            if k == 0:
                base[key] = (codes, pw)
            elif key in base and base[key][0] == codes:
                rec["difference_to_level0"] = paired_diff(y, pw, base[key][1])
            models.append(rec)
            table_bacc.setdefault(key, [None] * len(LEVELS))[k] = m["balanced_accuracy"]
            table_f1.setdefault(key, [None] * len(LEVELS))[k] = m["macro_f1"]
    return {"format": "lockin-posenoise-score/1", "protocol": PROTOCOL, "section": 5,
            "levels": [{"level": k, "sigma_t_m": s[0], "sigma_r_deg": s[1]} for k, s in enumerate(LEVELS)],
            "seed": SEED, "classes": list(CLASSES), "label_counts": label_counts(), "scored_crops": len(lab),
            "rules": {"no_crop": "behind_camera or out_of_frame: no crop, IoU 0, scored as a wrong answer (a miss of "
                                 "the true class; a false negative only in macro F1; confusion column 4)",
                      "model_error": "a crop the model refuses is scored like a crop without a window",
                      "iou": "windows clipped to the frame (the pixels the crops hold); share below 0.5 over all "
                             "crops (geometry.all) and over the scored crops (geometry.scored)",
                      "strict": "descriptive: crops that realtest_loc.targets would not select from the perturbed "
                                "pose are also scored wrong",
                      "difference_to_level0": "descriptive: paired crop bootstrap, 2,000 resamples, seed 0"},
            "bootstrap": {"resamples": S.BOOT, "seed": S.SEED},
            "missing_predictions": missing,
            "balanced_accuracy_by_level": table_bacc, "macro_f1_by_level": table_f1,
            "geometry": geometry_all(levels, lab),
            "level0_vs_test_predictions": {fam: level0_vs_test(fam, preds[(fam, 0)][0]["pred"]) for fam in FAMILIES
                                           if (fam, 0) in preds},
            "inputs": {"rows_sha256": {str(k): s for k, (_, s) in levels.items()},
                       "pred_sha256": {f"L{k}/pred3_{fam}.json": s for (fam, k), (_, s) in preds.items()},
                       "code_sha256": sha256_file(__file__)},
            "models": models}


def cmd_score(allow_missing: bool) -> str:
    if os.path.exists(SCORE_OUT):
        raise SystemExit(f"{SCORE_OUT} exists")
    res = score(allow_missing)
    write_new(SCORE_OUT, res)
    for key, v in res["balanced_accuracy_by_level"].items():
        print(f"{key:28s} " + " ".join("  -   " if x is None else f"{x:.4f}" for x in v))
    log(f"samedata lockin posenoise: scored {len(res['models'])} model-levels, {len(res['missing_predictions'])} "
        f"prediction files missing; {SCORE_OUT}")
    return SCORE_OUT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("cut", "predict", "geometry", "score"))
    ap.add_argument("--level", help="0-4 or all (cut, predict)")
    ap.add_argument("--family", choices=FAMILIES, help="predict: dino, jepa or vlm")
    ap.add_argument("--allow-missing", action="store_true", help="score: allow missing prediction files")
    a = ap.parse_args(argv)
    if a.cmd in ("cut", "predict") and a.level is None:
        ap.error("--level is required")
    if a.cmd == "cut":
        cmd_cut(levels_of(a.level))
    elif a.cmd == "predict":
        if not a.family:
            ap.error("--family is required")
        cmd_predict(levels_of(a.level), a.family)
    elif a.cmd == "geometry":
        cmd_geometry()
    else:
        cmd_score(a.allow_missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
