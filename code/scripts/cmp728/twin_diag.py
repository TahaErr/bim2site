"""twin_diag.py -- CMP 728: why does a twin pass or fail the PSNR gate? (exploratory, numbers only; D13, D20)

NEW file, written 2026-11-28 by the orchestrator. Nobody views an image: every image is read by code only.
Two reference points per floor:
1. Brush's own eval split (every 20th training-set frame, never trained on): its saved renders
   (twin/run_<fc>/eval_30000/<frame>.png, 1280x720) against the real frame reduced to the same size (INTER_AREA).
   These views lie inside the training trajectory (interpolation).
2. The robot's test views (twin_manifest.csv, full-frame PSNR from twin_eval.py at 1920x1080). These frames and every
   frame within 1.0 s of them were held out, so the twin must extrapolate.
For every view: the distance from its camera centre to the nearest TRAINING camera centre (metres, COLMAP frame of
the floor's SfM, metric through the PhD's registration scale is not applied: the numbers are SfM units) and the time
gap to the nearest training frame (seconds, from the frame names). Spearman rank correlation of PSNR with both.
Output: work/out/cmp728/analysis/twin_diag.json
CLI: python -B scripts/cmp728/twin_diag.py [--matched-res] [--twin-root DIR] [--out FILE]
Path flags added for the clean twins v2 (protocol D33): --twin-root (default work/out/cmp728/twin) moves every path
derived from the twin folder (twin_manifest.csv, holdout_<fc>.txt, run_<fc>/eval_30000, data_<fc>/images,
run_<fc>/export_30000.ply); --out (default work/out/cmp728/analysis/twin_diag.json) moves the output. Without them
the script behaves exactly as before. A --twin-root other than the default together with the default (v1) output
file is refused, so a forgotten --out cannot overwrite the v1 analysis.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TW = os.path.join(ROOT, "work", "out", "cmp728", "twin")
OUT = os.path.join(ROOT, "work", "out", "cmp728", "analysis")
FRAMES = {"1d": "work/frames/Kat_1d", "2d": "work/frames/Kat_2d"}
SPARSE = {"1d": "work/sfm/K2A_1d_gate_a/sparse/0", "2d": "work/sfm/K2A_2d_gate_a/sparse/0"}
TRE = re.compile(r"_t(\d+\.\d+)s")


def tsec(name):
    m = TRE.search(name)
    return float(m.group(1)) if m else float("nan")


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def summary(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)), "mean": float(v.mean())}


def _same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def main(tw=TW, out_json=None):
    default_out = os.path.join(OUT, "twin_diag.json")
    out_json = default_out if out_json is None else out_json
    if not _same(tw, TW) and _same(out_json, default_out):
        raise SystemExit("refusing: --twin-root %s with the default output would overwrite the v1 %s; pass --out"
                         % (tw, default_out))
    import cv2
    import pycolmap
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    man = list(csv.DictReader(open(os.path.join(tw, "twin_manifest.csv"), encoding="utf-8")))
    res = {"note": "EXPLORATORY; numbers only, no image viewed", "floors": {}}
    for fc in ("1d", "2d"):
        rec = pycolmap.Reconstruction(os.path.join(ROOT, SPARSE[fc]))
        centre = {im.name: np.asarray(im.projection_center()) for im in rec.images.values()}
        held = set(l.strip() for l in open(os.path.join(tw, "holdout_%s.txt" % fc), encoding="utf-8") if l.strip())
        eval_dir = os.path.join(tw, "run_%s" % fc, "eval_30000")
        data_imgs = set(os.listdir(os.path.join(tw, "data_%s" % fc, "images")))
        by_stem = {os.path.splitext(n)[0]: n for n in data_imgs}
        eval_png = sorted(os.listdir(eval_dir))                 # Brush saves <stem>.png; frames are <stem>.jpg
        eval_names = [by_stem[os.path.splitext(n)[0]] for n in eval_png]
        eval_set = set(eval_names)
        train = sorted(n for n in data_imgs if n not in eval_set and n in centre)
        if held & set(train):
            raise SystemExit("a held-out frame is in the training set")
        C = np.stack([centre[n] for n in train])
        T = np.array([tsec(n) for n in train])

        def near(name):
            c = centre[name]
            return float(np.sqrt(((C - c) ** 2).sum(1)).min()), float(np.abs(T - tsec(name)).min())

        ev = []
        for png, n in zip(eval_png, eval_names):
            src = os.path.join(eval_dir, png)
            cand = glob.glob(os.path.join(ROOT, FRAMES[fc], os.path.splitext(n)[0] + ".*"))
            if not cand or n not in centre:
                raise SystemExit("eval frame %s: no real frame or no pose" % n)
            r = cv2.imread(src, cv2.IMREAD_COLOR)
            g = cv2.imread(cand[0], cv2.IMREAD_COLOR)
            g = cv2.resize(g, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA)
            mse = float(np.mean((r.astype(np.float64) / 255 - g.astype(np.float64) / 255) ** 2))
            d, dt = near(n)
            ev.append({"psnr": 10 * np.log10(1 / max(mse, 1e-12)), "dist": d, "dt": dt})
        frames = {}
        for r in man:
            if r["floor_code"] == fc and r["frame"] not in frames:
                d, dt = near(r["frame"])
                frames[r["frame"]] = {"psnr": float(r["psnr_frame_db"]), "dist": d, "dt": dt}
        te = list(frames.values())
        matched = None
        if MATCHED:
            # the test views again, rendered at the eval split's size (1280x720) so both PSNRs use one resolution
            import torch
            import gs_render as G
            import twin_prep as TP
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            scene = G.to_device(G.load_ply(os.path.join(tw, "run_%s" % fc, "export_30000.ply")), dev)
            by_name = {im.name: im for im in rec.images.values()}
            cam = next(iter(rec.cameras.values()))
            fx, fy, cx, cy = list(cam.params)[:4]
            Wf, Hf = int(cam.width), int(cam.height)
            We, He = 1280, 720
            s = We / Wf
            ps = []
            for name in frames:
                R, t = TP.cam_from_world(by_name[name])
                img = G.render(scene, R, t, fx * s, fy * s, cx * s, cy * s, We, He).clamp(0, 1).cpu().numpy()
                g = cv2.imread(os.path.join(ROOT, FRAMES[fc], name), cv2.IMREAD_COLOR)
                g = cv2.resize(g, (We, He), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float64) / 255
                mse = float(np.mean((img.astype(np.float64) - g) ** 2))
                ps.append(10 * np.log10(1 / max(mse, 1e-12)))
            matched = summary(ps)
            matched["share_pass_20db"] = float(np.mean(np.asarray(ps) >= 20))
            del scene
            if dev == "cuda":
                torch.cuda.empty_cache()
        res["floors"][fc] = {
            "test_view_psnr_db_at_eval_size_1280x720": matched,
            "n_train_frames": len(train), "n_eval_frames": len(ev), "n_test_frames": len(te),
            "eval_split_psnr_db": summary([e["psnr"] for e in ev]),
            "test_view_psnr_db": summary([e["psnr"] for e in te]),
            "eval_nearest_train_dist_sfm": summary([e["dist"] for e in ev]),
            "test_nearest_train_dist_sfm": summary([e["dist"] for e in te]),
            "eval_nearest_train_dt_s": summary([e["dt"] for e in ev]),
            "test_nearest_train_dt_s": summary([e["dt"] for e in te]),
            "test_share_pass_20db": float(np.mean([e["psnr"] >= 20 for e in te])) if te else None,
            "spearman_test_psnr_vs_dist": spearman([e["psnr"] for e in te], [e["dist"] for e in te]),
            "spearman_test_psnr_vs_dt": spearman([e["psnr"] for e in te], [e["dt"] for e in te]),
        }
        print(fc, json.dumps(res["floors"][fc]))
    res["script_sha256"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


MATCHED = "--matched-res" in sys.argv

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--matched-res", action="store_true",
                    help="also render the test views at 1280x720 (GPU); read through MATCHED as before")
    ap.add_argument("--twin-root", default=None, help="twin folder (default work/out/cmp728/twin)")
    ap.add_argument("--out", default=None, help="output JSON (default work/out/cmp728/analysis/twin_diag.json)")
    a = ap.parse_args()

    def _abs(p):
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(ROOT, p))
    main(TW if a.twin_root is None else _abs(a.twin_root), None if a.out is None else _abs(a.out))
