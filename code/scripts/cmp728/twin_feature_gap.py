"""twin_feature_gap.py -- CMP 728: how close are twin renders to the real crops in DINOv2 space? (EXPLORATORY)

NEW file, written 2026-11-28 by the orchestrator, after the pre-registration; label-free, features only, no image.
On the gated viewpoints (twin frame PSNR >= 20 dB, twin_manifest_gated.csv) of the primary variant (noise):
- paired cosine similarity between each real crop and the twin crop rendered at the same window;
- for reference, the cosine of each of these real crops to its NEAREST simulator crop of each arm (3,000 seeded
  simulator crops per arm, the same subsample rule as domain_gap.py) and to a random other real crop;
- a linear twin-vs-real domain classifier (the domain_gap.py recipe, 5-fold ROC-AUC) on the same crops.
Output: work/out/cmp728/analysis/twin_feature_gap.json
CLI: python -B scripts/cmp728/twin_feature_gap.py [--gated FILE] [--twin-features NAME] [--out FILE]
Path flags added for the clean twins v2 (protocol D33): --gated (default work/out/cmp728/twin/twin_manifest_gated.csv),
--twin-features (default 'twin_noise': work/out/cmp728/features/<NAME>.npz; its hash is recorded under the key NAME
in inputs_sha256, so 'twin_noise' by default) and --out (default work/out/cmp728/analysis/twin_feature_gap.json).
Without them the script behaves exactly as before. Two guards for the flags: a non-default --gated or
--twin-features together with the default (v1) output file is refused, and every gated crop's sha256 must equal the
image sha256 of its row in the twin feature file, so v1 features cannot be paired with a v2 gate (or the reverse).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FEAT = os.path.join(ROOT, "work", "out", "cmp728", "features")
GATED = os.path.join(ROOT, "work", "out", "cmp728", "twin", "twin_manifest_gated.csv")
OUT = os.path.join(ROOT, "work", "out", "cmp728", "analysis")
ARMS = ("plain", "appearance", "clutter")


def load(name):
    p = os.path.join(FEAT, name + ".npz")
    with np.load(p, allow_pickle=False) as z:
        return z["ids"].astype(str), z["feats"].astype(np.float64), hashlib.sha256(open(p, "rb").read()).hexdigest()


def crop_sha256(name):
    """ids and per-row image sha256 of a features.py set."""
    with np.load(os.path.join(FEAT, name + ".npz"), allow_pickle=False) as z:
        if "sha256" not in z.files:
            raise SystemExit("%s.npz has no per-row sha256; cannot check it against the gated crops" % name)
        return z["ids"].astype(str), z["sha256"].astype(str)


def _same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def nrm(z):
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def summ(v):
    v = np.asarray(v, float)
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def main(gated_path=GATED, twin_features="twin_noise", out_json=None):
    default_out = os.path.join(OUT, "twin_feature_gap.json")
    out_json = default_out if out_json is None else out_json
    if (not _same(gated_path, GATED) or twin_features != "twin_noise") and _same(out_json, default_out):
        raise SystemExit("refusing: a non-default --gated or --twin-features with the default output would overwrite "
                         "the v1 %s; pass --out" % default_out)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    rng = np.random.default_rng(0)
    grows = [r for r in csv.DictReader(open(gated_path, encoding="utf-8")) if r["variant"] == "noise"]
    gated = [r["crop_id"] for r in grows]
    sid, ssha = crop_sha256(twin_features)
    spos = {s: i for i, s in enumerate(sid)}
    bad = [r["crop_id"] for r in grows
           if r["crop_id"] not in spos or ssha[spos[r["crop_id"]]].lower() != (r.get("sha256") or "").lower()]
    if bad:
        raise SystemExit("twin features %s do not belong to the gated crops of %s: %d of %d rows differ (e.g. %s)"
                         % (twin_features, gated_path, len(bad), len(grows), bad[:3]))
    rid, rf, rsha = load("real_noise")
    tid, tf, tsha = load(twin_features)
    rp, tp = {s: i for i, s in enumerate(rid)}, {s: i for i, s in enumerate(tid)}
    R = nrm(rf[[rp[c] for c in gated]])
    T = nrm(tf[[tp[c] for c in gated]])
    res = {"note": "EXPLORATORY, label-free, features only", "n_gated_noise": len(gated),
           "inputs_sha256": {"real_noise": rsha, twin_features: tsha,
                             "twin_manifest_gated": hashlib.sha256(open(gated_path, "rb").read()).hexdigest()}}
    res["paired_cos_real_twin"] = summ((R * T).sum(1))
    perm = rng.permutation(len(R))
    perm = np.where(perm == np.arange(len(R)), (perm + 1) % len(R), perm)
    res["cos_real_to_random_other_real"] = summ((R * R[perm]).sum(1))
    for a in ARMS:
        sid, sf, ssha = load("sim_" + a)
        idx = np.sort(np.random.default_rng(0).choice(len(sf), min(3000, len(sf)), replace=False))
        S = nrm(sf[idx])
        res["cos_real_to_nearest_sim_%s" % a] = summ((R @ S.T).max(1))
        res["inputs_sha256"]["sim_" + a] = ssha
    X = np.vstack([T, R])
    y = np.r_[np.zeros(len(T)), np.ones(len(R))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
    res["domain_auc_twin_vs_real"] = float(roc_auc_score(y, p[:, 1]))
    res["script_sha256"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "inputs_sha256"}, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--gated", default=None,
                    help="gated twin manifest (default work/out/cmp728/twin/twin_manifest_gated.csv)")
    ap.add_argument("--twin-features", default="twin_noise",
                    help="twin feature set name under work/out/cmp728/features/ (default twin_noise)")
    ap.add_argument("--out", default=None, help="output JSON (default work/out/cmp728/analysis/twin_feature_gap.json)")
    a = ap.parse_args()

    def _abs(p):
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(ROOT, p))
    main(GATED if a.gated is None else _abs(a.gated), a.twin_features, None if a.out is None else _abs(a.out))
