"""predict_twin.py -- CMP 728: the trained heads on the twin renders of the real test views (secondary metric
'twin fidelity', protocol D13, D17(c), D20).

NEW file, written 2026-11-28 by the orchestrator. It adds nothing to the method: it applies the frozen heads of
train_head.py, unchanged, to DINOv2 features of the twin crops that twin_eval.py rendered at the real crop windows.

Inputs
  work/out/cmp728/twin/twin_manifest.csv   (twin_eval.py) crop_id, variant, floor_code, frame, psnr_frame_db,
                                           gate_pass, twin_crop_path, sha256; crop_id = the real crop's id.
  work/out/cmp728/features/twin_<variant>.npz  (features.py --set twin_<variant> --list twin_manifest.csv
                                           --ids-col crop_id --path-col twin_crop_path --filter variant=<variant>)
  work/out/cmp728/models/<arm>_seed<k>.pt/.json  (train_head.py; each .pt is checked against its record)
Rules
  - Only twin crops whose frame passed the proposal's PSNR gate (gate_pass == 1, frame PSNR >= 20 dB) get a
    prediction. score.py then restricts twin fidelity to the viewpoints that have a twin prediction (D17(c)).
  - The feature file's extractor must equal each model's training extractor (train_head's rule), and every feature
    row's image sha256 must equal the twin manifest's.
  - Outputs are written once. Identical bytes are left alone; different bytes are an error (rule 5 spirit: twin
    predictions are hashed before any scoring). There is no overwrite option; a change needs a new output folder.
Outputs
  work/out/cmp728/preds_twin/<variant>/<arm>_seed<k>.csv  (train_head's format: crop_id, model, seed, pred, p_*)
  work/out/cmp728/preds_twin/<variant>/index.json         sha256 of every CSV, of the models, features, manifest
                                                          and this script; the gate counts.
CLI: python -B scripts/cmp728/predict_twin.py [--variant noise|zero|both] [--twin-root DIR] [--features-prefix P]
                                            [--out-dir DIR]
Path flags added for the clean twins v2 (protocol D33): --twin-root (default work/out/cmp728/twin; its
twin_manifest.csv is used), --features-prefix (default 'twin': work/out/cmp728/features/<P>_<variant>.npz) and
--out-dir (default work/out/cmp728/preds_twin; files go to <DIR>/<variant>/). Without them the script behaves
exactly as before.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only (protocol rule 7)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import train_head as T  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "work", "out", "cmp728")
TWIN_MAN = os.path.join(OUT, "twin", "twin_manifest.csv")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def run(variant, twin_man=TWIN_MAN, features_prefix="twin", out_root=None):
    rows = [r for r in csv.DictReader(open(twin_man, encoding="utf-8")) if r["variant"] == variant]
    if not rows:
        raise SystemExit("no twin rows for variant %s" % variant)
    feat_path = os.path.join(OUT, "features", "%s_%s.npz" % (features_prefix, variant))
    ids, feats, shas, meta = T._load_npz(feat_path)
    ext = T.extractor_of(meta, feat_path)
    pos = {s: i for i, s in enumerate(ids)}
    keep, order = [], []
    for r in rows:
        if r["crop_id"] not in pos:
            raise SystemExit("no twin feature for %s" % r["crop_id"])
        if shas[pos[r["crop_id"]]] != r["sha256"].lower():
            raise SystemExit("twin crop %s: feature sha256 differs from the twin manifest" % r["crop_id"])
        if r["gate_pass"] == "1":
            keep.append(r["crop_id"])
            order.append(pos[r["crop_id"]])
    if len(set(keep)) != len(keep):
        raise SystemExit("duplicate twin crop ids")
    X = feats[np.array(order, dtype=int)] if order else np.zeros((0, feats.shape[1]), np.float32)
    out_dir = os.path.join(OUT, "preds_twin", variant) if out_root is None else os.path.join(out_root, variant)
    os.makedirs(out_dir, exist_ok=True)
    files, models = {}, {}
    for arm in T.ARMS:
        for seed in T.SEEDS:
            pt, js = T.model_paths(OUT, arm, seed)
            rec = T._read_json(js)
            if sha256_file(pt) != rec["model"]["sha256"]:
                raise SystemExit("%s: sha256 differs from its record" % pt)
            T._same_extractor(rec["features"]["extractor"], ext, "%s_seed%d vs %s" % (arm, seed, rel(feat_path)))
            model = T.load_head(pt)[0]
            path = os.path.join(out_dir, "%s_seed%d.csv" % (arm, seed))
            data = T.predictions_csv(keep, arm, seed, T.predict_proba(model, X))
            sha = hashlib.sha256(data).hexdigest()
            if os.path.exists(path):
                if open(path, "rb").read() != data:
                    raise SystemExit("%s exists with other predictions; write to a new folder instead" % path)
            else:
                with open(path + ".tmp", "wb") as f:
                    f.write(data)
                os.replace(path + ".tmp", path)
            files[os.path.basename(path)] = sha
            models["%s_seed%d" % (arm, seed)] = {"path": rel(pt), "sha256": rec["model"]["sha256"]}
    index = {"variant": variant, "n_twin_rows": len(rows), "n_gate_pass": len(keep),
             "n_gate_fail": len(rows) - len(keep), "gate": "frame PSNR >= 20 dB (twin_eval.py)",
             "files_sha256": files, "models": models,
             "features": {"path": rel(feat_path), "sha256": sha256_file(feat_path)},
             "twin_manifest": {"path": rel(twin_man), "sha256": sha256_file(twin_man)},
             "script_sha256": sha256_file(os.path.abspath(__file__))}
    ip = os.path.join(out_dir, "index.json")
    if os.path.exists(ip):
        old = json.load(open(ip, encoding="utf-8"))
        if old != index:
            raise SystemExit("%s exists with other content; write to a new folder instead" % ip)
    else:
        with open(ip + ".tmp", "w", encoding="utf-8") as f:
            json.dump(index, f, indent=1)
        os.replace(ip + ".tmp", ip)
    print(json.dumps({k: index[k] for k in ("variant", "n_twin_rows", "n_gate_pass", "n_gate_fail")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["noise", "zero", "both"], default="both")
    ap.add_argument("--twin-root", default=None, help="twin folder whose twin_manifest.csv is used "
                                                      "(default work/out/cmp728/twin)")
    ap.add_argument("--features-prefix", default="twin", help="features file work/out/cmp728/features/"
                                                              "<prefix>_<variant>.npz (default 'twin')")
    ap.add_argument("--out-dir", default=None, help="output folder (default work/out/cmp728/preds_twin)")
    a = ap.parse_args()

    def _abs(p):
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(ROOT, p))
    man = TWIN_MAN if a.twin_root is None else os.path.join(_abs(a.twin_root), "twin_manifest.csv")
    for v in (["noise", "zero"] if a.variant == "both" else [a.variant]):
        run(v, man, a.features_prefix, None if a.out_dir is None else _abs(a.out_dir))
