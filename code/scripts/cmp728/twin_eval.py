"""CMP 728: twin renders at the real test views and the PSNR gate (protocol D13; secondary metric 'twin fidelity').

For every row of work/out/cmp728/real/crops_manifest.csv (both variants):
- the twin of that floor (Brush export work/out/cmp728/twin/run_<fc>/export_30000.ply, trained WITHOUT the robot's test
  frames and their +-1 s neighbours) is rendered from the frame's own COLMAP camera (the original map
  work/sfm/K2A_<fc>_gate_a/sparse/0; the PLY lives in the same COLMAP world frame, identity map, verified);
- the full 1920x1080 render is compared with the real frame: PSNR per frame (numbers only; nobody views the images);
- the crop window of the real crop (x0, y0, x1, y1 in full-frame pixels) is rendered directly at 576x768 with
  gs_render.render(window=...), pixels outside the 1920x1080 frame are set to grey 128 exactly as in real crops, and
  the result is written as JPEG q90 to work/out/cmp728/twin/crops/<variant>/<crop_id>.jpg.
A view passes the proposal's gate if its frame PSNR is >= 20 dB; twin fidelity is scored on passing views only.
Outputs: work/out/cmp728/twin/twin_manifest.csv (crop_id, variant, floor_code, frame, psnr_frame_db, gate_pass,
twin_crop_path, sha256) and twin_eval.json (summary, input hashes). Twin crops and renders show the real site: never
view them.

CLI: python -B scripts/cmp728/twin_eval.py run [--step 30000] [--twin-root DIR]
--twin-root (path flag added for the clean twins v2, protocol D33; default work/out/cmp728/twin) moves every path
derived from the twin folder: run_<fc>/export_<step>.ply, holdout_<fc>.txt, crops/<variant>/, twin_manifest.csv
and twin_eval.json. Without it the script behaves exactly as before.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MAN = os.path.join(ROOT, "work", "out", "cmp728", "real", "crops_manifest.csv")
TW = os.path.join(ROOT, "work", "out", "cmp728", "twin")
SPARSE = {"1d": "work/sfm/K2A_1d_gate_a/sparse/0", "2d": "work/sfm/K2A_2d_gate_a/sparse/0"}
FRAMES = {"1d": "work/frames/Kat_1d", "2d": "work/frames/Kat_2d"}
GATE_DB = 20.0


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def floor_code_of(row):
    fc = row.get("floor_code") or row.get("floor")
    if fc in ("Kat_1", "1d"):
        return "1d"
    if fc in ("Kat_2", "2d"):
        return "2d"
    raise ValueError(fc)


def run(step=30000, tw=TW):
    import cv2
    import torch
    import pycolmap
    import gs_render as G
    import twin_prep as TP
    import croprule
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(MAN, encoding="utf-8")))
    out_rows, by_floor = [], {}
    for r in rows:
        by_floor.setdefault(floor_code_of(r), []).append(r)
    psnr_cache, info = {}, {"step": step, "gate_db": GATE_DB, "inputs": {}, "floors": {}}
    for fc, rs in sorted(by_floor.items()):
        ply = os.path.join(tw, "run_%s" % fc, "export_%d.ply" % step)
        hold = os.path.join(tw, "holdout_%s.txt" % fc)
        held = set(l.strip() for l in open(hold, encoding="utf-8") if l.strip())
        info["inputs"][ply] = sha256_file(ply)
        scene = G.to_device(G.load_ply(ply), dev)
        rec = pycolmap.Reconstruction(os.path.join(ROOT, SPARSE[fc]))
        by_name = {im.name: im for im in rec.images.values()}
        cam = next(iter(rec.cameras.values()))
        fx, fy, cx, cy = list(cam.params)[:4]
        W, H = int(cam.width), int(cam.height)
        t0 = time.time()
        for r in rs:
            frame = r["frame"]
            if frame not in held:
                raise RuntimeError("test frame %s was not held out of the twin" % frame)
            R, t = TP.cam_from_world(by_name[frame])
            if frame not in psnr_cache:
                full = G.render(scene, R, t, fx, fy, cx, cy, W, H).clamp(0, 1).cpu().numpy()
                real = cv2.imread(os.path.join(ROOT, FRAMES[fc], frame), cv2.IMREAD_COLOR)[:, :, ::-1] / 255.0
                mse = float(np.mean((full - real) ** 2))
                psnr_cache[frame] = 10 * np.log10(1.0 / max(mse, 1e-12))
            x0, y0, x1, y1 = [int(float(r[k])) for k in ("x0", "y0", "x1", "y1")]
            img = G.render(scene, R, t, fx, fy, cx, cy, W, H, window=[x0, y0, x1, y1],
                           out_size=croprule.OUT_WH).clamp(0, 1).cpu().numpy()
            # grey 128 outside the 1920x1080 frame, as the real crop rule does
            hh, ww = img.shape[:2]
            us = x0 + (np.arange(ww) + 0.5) * (x1 - x0) / ww
            vs = y0 + (np.arange(hh) + 0.5) * (y1 - y0) / hh
            outside = (vs[:, None] < 0) | (vs[:, None] >= H) | (us[None, :] < 0) | (us[None, :] >= W)
            bgr = (img[:, :, ::-1] * 255.0 + 0.5).astype(np.uint8)
            bgr[outside] = 128
            d = os.path.join(tw, "crops", r["variant"])
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, r["crop_id"] + ".jpg")
            data = croprule.encode_jpeg(bgr, 90)
            with open(p + ".tmp", "wb") as f:
                f.write(data)
            os.replace(p + ".tmp", p)
            out_rows.append({"crop_id": r["crop_id"], "variant": r["variant"], "floor_code": fc, "frame": frame,
                             "psnr_frame_db": round(psnr_cache[frame], 3),
                             "gate_pass": int(psnr_cache[frame] >= GATE_DB),
                             "twin_crop_path": os.path.relpath(p, ROOT).replace("\\", "/"),
                             "sha256": hashlib.sha256(data).hexdigest()})
        ps = [psnr_cache[r["frame"]] for r in rs]
        info["floors"][fc] = {"views": len(rs), "frames": len(set(r["frame"] for r in rs)),
                              "psnr_median": float(np.median(ps)), "psnr_p10": float(np.percentile(ps, 10)),
                              "share_pass": float(np.mean([p >= GATE_DB for p in ps])), "seconds": time.time() - t0}
        del scene
        torch.cuda.empty_cache() if dev == "cuda" else None
    p = os.path.join(tw, "twin_manifest.csv")
    with open(p + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    os.replace(p + ".tmp", p)
    info["script_sha256"] = sha256_file(os.path.abspath(__file__))
    info["manifest_sha256"] = sha256_file(MAN)
    with open(os.path.join(tw, "twin_eval.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--step", type=int, default=30000)
    ap.add_argument("--twin-root", default=None,
                    help="twin folder (default work/out/cmp728/twin); relative paths are taken from the project root")
    a = ap.parse_args()
    tw = TW if a.twin_root is None else os.path.normpath(
        a.twin_root if os.path.isabs(a.twin_root) else os.path.join(ROOT, a.twin_root))
    run(a.step, tw)
