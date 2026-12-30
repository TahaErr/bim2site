"""CMP 728: build a Brush (Gaussian splatting) training set from a floor's COLMAP model (protocol D13).

The set is written in COLMAP's TXT format (cameras.txt, images.txt, points3D.txt), which every 3DGS loader reads,
because the source models use COLMAP 4.x (rigs.bin, frames.bin). The OPENCV camera becomes PINHOLE (fx, fy, cx, cy;
the distortion k1 is about 0.007 and is ignored here, as in the course projector). Held-out frames (the robot's test
frames and their neighbours) are left out of images.txt and are not copied, so a twin render at a test pose is a
novel view. Points are subsampled with a fixed seed; tracks are not written (3DGS needs positions and colours only).

The pose conversion is checked: projecting the stored 3D points of a few images must reproduce their stored 2D
observations (median error reported).

CLI:
  python -B scripts/cmp728/twin_prep.py make --floor 1d --out work/out/cmp728/twin/data_1d [--holdout FILE]
         [--every 1] [--max-points 400000]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SPARSE = {"1d": "work/sfm/K2A_1d_gate_a/sparse/0", "2d": "work/sfm/K2A_2d_gate_a/sparse/0"}
FRAMES = {"1d": "work/frames/Kat_1d", "2d": "work/frames/Kat_2d"}


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0."""
    m = R
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def cam_from_world(img):
    """(R, t) of pycolmap's cam_from_world for an image (method or property, depending on version)."""
    cfw = img.cam_from_world() if callable(getattr(img, "cam_from_world", None)) else img.cam_from_world
    M = np.asarray(cfw.matrix())
    return M[:, :3].copy(), M[:, 3].copy()


def load(floor):
    import pycolmap
    return pycolmap.Reconstruction(os.path.join(ROOT, SPARSE[floor]))


def check_poses(rec, n_images=5):
    """Median reprojection error (px, pinhole without distortion) of stored points on a few images."""
    errs = []
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = list(cam.params)[:4]
    for img in list(rec.images.values())[:n_images]:
        R, t = cam_from_world(img)
        for p2 in img.points2D:
            if not p2.has_point3D():
                continue
            X = rec.points3D[p2.point3D_id].xyz
            Xc = R @ X + t
            uv = np.array([fx * Xc[0] / Xc[2] + cx, fy * Xc[1] / Xc[2] + cy])
            errs.append(float(np.linalg.norm(uv - np.asarray(p2.xy))))
    return float(np.median(errs)), len(errs)


def make(floor, out, holdout=(), every=1, max_points=400_000, seed=20261128, copy_images=True):
    rec = load(floor)
    med, n = check_poses(rec)
    if med > 3.0:
        raise RuntimeError("pose conversion check failed: median reprojection %.2f px" % med)
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = list(cam.params)[:4]
    sp = os.path.join(out, "sparse", "0")
    im_dir = os.path.join(out, "images")
    os.makedirs(sp, exist_ok=True)
    os.makedirs(im_dir, exist_ok=True)
    hold = set(holdout)
    imgs = sorted(rec.images.values(), key=lambda i: i.name)
    kept = [im for k, im in enumerate(imgs) if im.name not in hold and k % every == 0]
    with open(os.path.join(sp, "cameras.txt"), "w") as f:
        f.write("# Camera list\n1 PINHOLE %d %d %.6f %.6f %.6f %.6f\n" % (cam.width, cam.height, fx, fy, cx, cy))
    with open(os.path.join(sp, "images.txt"), "w") as f:
        f.write("# Image list\n")
        for k, im in enumerate(kept, 1):
            R, t = cam_from_world(im)
            q = rot_to_quat_wxyz(R)
            f.write("%d %.12f %.12f %.12f %.12f %.9f %.9f %.9f 1 %s\n\n" % (k, *q, *t, im.name))
    ids = np.array(sorted(rec.points3D.keys()))
    rng = np.random.default_rng(seed)
    if len(ids) > max_points:
        ids = np.sort(rng.choice(ids, max_points, replace=False))
    with open(os.path.join(sp, "points3D.txt"), "w") as f:
        f.write("# 3D point list\n")
        for k, pid in enumerate(ids, 1):
            p = rec.points3D[int(pid)]
            x, y, z = p.xyz
            r, g, b = [int(c) for c in p.color]
            f.write("%d %.6f %.6f %.6f %d %d %d %.4f\n" % (k, x, y, z, r, g, b, float(p.error)))
    if copy_images:
        src = os.path.join(ROOT, FRAMES[floor])
        for im in kept:
            d = os.path.join(im_dir, im.name)
            if not os.path.exists(d):
                shutil.copy2(os.path.join(src, im.name), d)
    info = {"floor": floor, "source": SPARSE[floor], "n_images_source": len(imgs), "n_images_kept": len(kept),
            "n_holdout_requested": len(hold), "n_holdout_found": sum(im.name in hold for im in imgs),
            "every": every, "n_points": int(len(ids)), "camera": [cam.width, cam.height, fx, fy, cx, cy],
            "pose_check_median_px": med, "pose_check_n": n,
            "script_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()}
    with open(os.path.join(out, "prep.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "check"])
    ap.add_argument("--floor", choices=["1d", "2d"], required=True)
    ap.add_argument("--out")
    ap.add_argument("--holdout", help="text file with one frame name per line to leave out")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max-points", type=int, default=400_000)
    a = ap.parse_args()
    if a.cmd == "check":
        print(check_poses(load(a.floor)))
        return
    hold = [l.strip() for l in open(a.holdout)] if a.holdout else []
    make(a.floor, os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out, hold, a.every, a.max_points)


if __name__ == "__main__":
    sys.exit(main())
