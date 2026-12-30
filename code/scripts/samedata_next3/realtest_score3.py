"""Score the three-class models on the user's labels of the real test (frozen before scoring).

Labels: each crop's last answer in <test>/answers.jsonl; dokulmus, kalipta and filiz are scored, belirsiz and hatali
are left out and counted. Predictions: <test>[_<variant>]/pred3_<family>[_<variant>].json, the class with the
highest probability. Per model (variant x family x arm), pooled over the given storeys and per storey: n, accuracy with
a Wilson 95 % interval, balanced accuracy (mean recall over the classes present) with a bootstrap 95 % interval (2,000
resamples of the crops, seed 0), macro F1, per-class recall and the confusion matrix (rows true, columns predicted).

  python -B scripts/samedata/realtest_score3.py --tests bim_s1,bim_s2,bim_s3 --out scores3_s123
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(os.path.dirname(os.path.dirname(HERE)), "work", "out", "samedata", "realtest")
CLASSES = ("dokulmus", "kalipta", "filiz")
LEFT_OUT = ("belirsiz", "hatali", "hatalı")
VARIANTS = ("window", "tight", "mask")
FAMILIES = ("dino", "jepa", "vlm")
BOOT, SEED = 2000, 0


def labels_of(test_dir: str) -> dict:
    last = {}
    with open(os.path.join(test_dir, "answers.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                last[r["code"]] = r["label"]
    return last


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """y, p: class indices. Recall and F1 over the classes present in y."""
    present = [c for c in range(len(CLASSES)) if (y == c).any()]
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(conf, (y, p), 1)
    rec = {CLASSES[c]: round(float(conf[c, c] / conf[c].sum()), 4) for c in present}
    f1 = []
    for c in present:
        tp, fp, fn = conf[c, c], conf[:, c].sum() - conf[c, c], conf[c].sum() - conf[c, c]
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    k = int((y == p).sum())
    return {"n": int(len(y)), "accuracy": round(k / len(y), 4) if len(y) else None, "accuracy_ci": wilson(k, len(y)),
            "balanced_accuracy": round(float(np.mean(list(rec.values()))), 4) if rec else None,
            "macro_f1": round(float(np.mean(f1)), 4) if f1 else None, "recall": rec, "confusion": conf.tolist()}


def boot_bacc(y: np.ndarray, p: np.ndarray):
    if len(y) == 0:
        return None
    rng = np.random.default_rng(SEED)
    v = []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        yy, pp = y[i], p[i]
        v.append(np.mean([float((pp[yy == c] == c).mean()) for c in range(len(CLASSES)) if (yy == c).any()]))
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def score(tests: list) -> dict:
    lab, storey_of = {}, {}
    counts = {}
    for t in tests:
        L = labels_of(os.path.join(TEST, t))
        counts[t] = {k: sum(v == k for v in L.values()) for k in CLASSES + ("belirsiz", "hatali")}
        counts[t]["hatali"] += sum(v == "hatalı" for v in L.values())
        for code, v in L.items():
            if v in CLASSES:
                lab[(t, code)] = CLASSES.index(v)
                storey_of[(t, code)] = t
    models, missing = [], []
    for var in VARIANTS:
        for fam in FAMILIES:
            preds = {}
            for t in tests:
                d = os.path.join(TEST, t if var == "window" else f"{t}_{var}")
                f = os.path.join(d, f"pred3_{fam}" + ("" if var == "window" else f"_{var}") + ".json")
                if not os.path.exists(f):
                    missing.append(os.path.relpath(f, TEST))
                    continue
                js = json.load(open(f, encoding="utf-8"))
                assert tuple(js["classes"]) == CLASSES, f
                for arm, pc in js["pred"].items():
                    for code, pr in pc.items():
                        preds.setdefault(arm, {})[(t, code)] = int(np.argmax(pr))
            for arm, pc in sorted(preds.items()):
                keys = [k for k in lab if k in pc]
                y = np.array([lab[k] for k in keys], int)
                p = np.array([pc[k] for k in keys], int)
                m = {"variant": var, "family": fam, "arm": arm, "storeys": sorted({storey_of[k] for k in keys}),
                     **metrics(y, p), "balanced_accuracy_ci": boot_bacc(y, p), "per_storey": {}}
                for t in tests:
                    sel = np.array([storey_of[k] == t for k in keys], bool)
                    if sel.any():
                        m["per_storey"][t] = metrics(y[sel], p[sel])
                models.append(m)
    return {"format": "realtest-score3/1", "tests": tests, "classes": CLASSES, "label_counts": counts,
            "scored_crops": len(lab), "missing_predictions": missing, "bootstrap": {"resamples": BOOT, "seed": SEED},
            "models": models}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tests", required=True, help="comma-separated test folders under realtest/")
    ap.add_argument("--out", required=True, help="output stem under realtest/ (no overwrite)")
    a = ap.parse_args(argv)
    path = os.path.join(TEST, a.out + ".json")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    res = score(a.tests.split(","))
    with open(path, "xb") as fh:
        fh.write((json.dumps(res, indent=1) + "\n").encode("utf-8"))
    print(f"{len(res['models'])} models, {res['scored_crops']} scored crops, {len(res['missing_predictions'])} "
          f"prediction files missing; {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
