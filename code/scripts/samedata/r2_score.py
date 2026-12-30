"""Round two scoring (lock-in addendum B, section 9): Qwen3-VL-4B fine-tuned (seeds 0-2) against its own zero-shot,
per variant, on the 11 Nov test (frozen scorer's balanced accuracy, element bootstrap as realtest_cluster_ci) and the
18 Nov test (accuracy, same bootstrap). References: the round-one 3B VLM of the Isaac Sim varied-light arm (window
seeds 0-2, mask seed 0) and the Qwen3-VL 8B zero-shot through Ollama (descriptive only).

  python -B scripts/samedata/r2_score.py --out r2_scores
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import realtest_score3 as SC                                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "work", "out", "samedata", "lockin")
BOOT, SEED = 2000, 0
TESTS = {"1111": ("bim_s1", "bim_s2", "bim_s3"), "1811": ("bim18_s2", "bim18_s3")}


def model_files(variant: str) -> dict:
    """label -> (file name inside the test folder, arm key, zero_shot)."""
    v = "" if variant == "window" else f"_{variant}"
    m = {"q3vl4b zero-shot": (f"pred3_q3vl4b_zs{v}.json", "q3vl4b_zs", False)}
    for s in (0, 1, 2):
        m[f"q3vl4b seed {s}"] = (f"pred3_q3vl4b_seed{s}{v}.json", f"q3vl4b_seed{s}", False)
    m["3B seed 0"] = (f"pred3_vlm{v}.json", "isaac_varied", False)
    if variant == "window":
        for s in (1, 2):
            m[f"3B seed {s}"] = (f"pred3_vlm_seed{s}.json", "isaac_varied", False)
    m["qwen3-vl 8B zero-shot (Ollama)"] = (f"pred3_zs_qwen3vl8b{v}.json", None, True)
    return m


def pred_index(vec, zero_shot: bool) -> int:
    v = np.asarray(vec, float)
    return -1 if zero_shot and not v.any() else int(np.argmax(v))


def ci(v):
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def score(tests, variant: str, metric: str) -> dict:
    crops = []
    for t in tests:
        lab = SC.labels_of(os.path.join(SC.TEST, t))
        for r in json.load(open(os.path.join(SC.TEST, t, "rows.json"), encoding="utf-8"))["rows"]:
            y = lab.get(r["code"])
            if y in SC.CLASSES:
                crops.append((t, r["code"], SC.CLASSES.index(y), f"{t}/{r['element']}"))
    keys = sorted({c[3] for c in crops})
    kix = {k: i for i, k in enumerate(keys)}
    E = len(keys)
    e_of = np.array([kix[c[3]] for c in crops])
    y = np.array([c[2] for c in crops])
    st = np.array([k.split("/")[0] for k in keys])
    T = np.zeros((E, 3))
    np.add.at(T, (e_of, y), 1)
    labels, C = [], []
    for lab_, (fname, arm, zs) in model_files(variant).items():
        sub = (lambda t: t) if variant == "window" else (lambda t: f"{t}_{variant}")
        files = {t: os.path.join(SC.TEST, sub(t), fname) for t in tests}
        if not all(os.path.exists(f) for f in files.values()):
            continue
        P = {t: json.load(open(f, encoding="utf-8"))["pred"] for t, f in files.items()}
        a = arm or sorted(P[tests[0]])[0]
        p = np.array([pred_index(P[c[0]][a][c[1]], zs) for c in crops])
        Ce = np.zeros((E, 3))
        np.add.at(Ce, (e_of, y), (p == y).astype(float))
        labels.append(lab_)
        C.append(Ce)
    if not labels:
        return {"models": {}}
    C = np.stack(C)
    rng = np.random.default_rng(SEED)
    W = np.zeros((BOOT, E))
    for t in tests:
        idx = np.flatnonzero(st == t)
        for b in range(BOOT):
            W[b] += np.bincount(rng.choice(idx, len(idx)), minlength=E)

    def stat(wt):                                             # (B, E) weights -> (B, models)
        tot = wt @ T
        cor = np.einsum("be,mec->bmc", wt, C)
        if metric == "accuracy":
            return cor.sum(-1) / np.maximum(tot.sum(-1), 1)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(tot[:, None, :] > 0, cor / np.maximum(tot[:, None, :], 1), np.nan)
        return np.nanmean(r, axis=-1)

    res = {"metric": metric, "tests": list(tests), "variant": variant, "crops": len(crops), "elements": E,
           "models": {}, "contrasts": {}}
    views = [("pooled", np.ones(E))] + ([("storey 2", (st == tests[1] if len(tests) == 3 else st == tests[0])
                                          .astype(float))] if True else [])
    for vname, mask in views:
        B = stat(W * mask)
        pt = stat((np.ones(E) * mask)[None])[0]
        for i, lab_ in enumerate(labels):
            res["models"].setdefault(lab_, {})[vname] = round(float(pt[i]), 4)
        ft = [i for i, l_ in enumerate(labels) if l_.startswith("q3vl4b seed")]
        zs = [i for i, l_ in enumerate(labels) if l_ == "q3vl4b zero-shot"]
        b3 = [i for i, l_ in enumerate(labels) if l_.startswith("3B seed")]
        o8 = [i for i, l_ in enumerate(labels) if l_.startswith("qwen3-vl 8B")]
        pairs = []
        if ft and zs:
            pairs.append((f"q3vl4b fine-tuned (mean of {len(ft)} seeds) - q3vl4b zero-shot", ft, zs))
        if ft and b3:
            pairs.append((f"q3vl4b fine-tuned (mean of {len(ft)}) - 3B (mean of {len(b3)})", ft, b3))
        if ft and o8:
            pairs.append((f"q3vl4b fine-tuned (mean of {len(ft)}) - qwen3-vl 8B zero-shot (Ollama)", ft, o8))
        if zs and o8:
            pairs.append(("q3vl4b zero-shot - qwen3-vl 8B zero-shot (Ollama)", zs, o8))
        for name, g1, g0 in pairs:
            d = B[:, g1].mean(1) - B[:, g0].mean(1)
            res["contrasts"][f"{name}, {vname}"] = {"difference": round(float(pt[g1].mean() - pt[g0].mean()), 4),
                                                   "ci_elements": ci(d),
                                                   "share_resamples_above_0": round(float((d > 0).mean()), 4)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = os.path.join(OUT, a.out + ".json")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    doc = {"format": "r2-scores/1", "protocol": "docs/superpowers/specs/2026-12-20-lockin-protocol-addB.md",
           "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "element, within storey"}, "results": {}}
    for visit, metric in (("1111", "balanced_accuracy"), ("1811", "accuracy")):
        for variant in ("window", "mask"):
            doc["results"][f"{visit} {variant}"] = score(TESTS[visit], variant, metric)
    with open(out, "xb") as fh:
        fh.write((json.dumps(doc, indent=1) + "\n").encode("utf-8"))
    for k, r in doc["results"].items():
        print("==", k, r.get("metric"))
        for m, v in r["models"].items():
            print("  ", m, v)
        for c, v in r.get("contrasts", {}).items():
            print("  *", c, v)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
