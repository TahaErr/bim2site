"""Paired element bootstrap of the trained models against the zero-shot baselines (night 20 Dec 2026, lock-in
protocol section 1). Same resamples as realtest_cluster_ci.py (elements resampled within storey, 2,000 resamples,
default_rng(0), storeys in the given order); labels and crop set as realtest_score3.py (last answer per crop, hatali
and belirsiz left out); trained predictions = argmax of pred3_<family>[_<variant>].json; a zero-shot answer is the
argmax of its one-hot vector and an all-zero vector (invalid) counts wrong, as lockin_baselines.py. Contrasts, pooled
and on storey 2: each trained arm minus each zero-shot model, the family mean over its arms minus each zero-shot
model, and the zero-shot models against each other.

  python -B scripts/samedata/lockin_zs_ci.py --tests bim_s1,bim_s2,bim_s3 --variant window --out zs_ci_s123_window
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
ZS_TAGS = ("qwen25vl7b", "qwen3vl8b")


def pred_index(vec) -> int:
    v = np.asarray(vec, float)
    return -1 if not v.any() else int(np.argmax(v))


def ci(v):
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def bacc(tot, cor):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(tot > 0, cor / np.maximum(tot, 1), np.nan)
    return np.nanmean(r, axis=-1)


def run(root: str, tests: list, zs_tags, variant: str, storey2: str = "bim_s2", boot: int = BOOT) -> dict:
    crops = []
    for t in tests:
        lab = SC.labels_of(os.path.join(root, t))
        for r in json.load(open(os.path.join(root, t, "rows.json"), encoding="utf-8"))["rows"]:
            y = lab.get(r["code"])
            if y in SC.CLASSES:
                crops.append((t, r["code"], SC.CLASSES.index(y), f"{t}/{r['element']}"))
    keys = sorted({c[3] for c in crops})
    kix = {k: i for i, k in enumerate(keys)}
    E = len(keys)
    e_of = np.array([kix[c[3]] for c in crops])
    y = np.array([c[2] for c in crops])
    st_of_e = np.array([k.split("/")[0] for k in keys])
    T = np.zeros((E, 3))
    np.add.at(T, (e_of, y), 1)
    sub = lambda t: t if variant == "window" else f"{t}_{variant}"          # noqa: E731
    suf = "" if variant == "window" else f"_{variant}"
    models, C = [], []

    def add(kind, fam, arm, preds, zero_shot):
        p = np.array([pred_index(preds[c[0]][c[1]]) if zero_shot else int(np.argmax(preds[c[0]][c[1]]))
                      for c in crops])
        Ce = np.zeros((E, 3))
        np.add.at(Ce, (e_of, y), (p == y).astype(float))
        models.append({"kind": kind, "family": fam, "arm": arm})
        C.append(Ce)

    for fam in SC.FAMILIES:
        files = {t: os.path.join(root, sub(t), f"pred3_{fam}{suf}.json") for t in tests}
        if not all(os.path.exists(f) for f in files.values()):
            continue
        P = {t: json.load(open(f, encoding="utf-8"))["pred"] for t, f in files.items()}
        for arm in sorted(P[tests[0]]):
            add("trained", fam, arm, {t: P[t][arm] for t in tests}, False)
    for tag in zs_tags:
        files = {t: os.path.join(root, sub(t), f"pred3_zs_{tag}{suf}.json") for t in tests}
        if not all(os.path.exists(f) for f in files.values()):
            continue
        P = {t: json.load(open(f, encoding="utf-8"))["pred"] for t, f in files.items()}
        arm = sorted(P[tests[0]])[0]
        add("zeroshot", "zs", tag, {t: P[t][arm] for t in tests}, True)
    C = np.stack(C)
    rng = np.random.default_rng(SEED)
    W = np.zeros((boot, E))
    for t in tests:
        idx = np.flatnonzero(st_of_e == t)
        for b in range(boot):
            W[b] += np.bincount(rng.choice(idx, len(idx)), minlength=E)
    res = {}
    for name, mask in (("pooled", np.ones(E)), (storey2, (st_of_e == storey2).astype(float))):
        if not mask.any():
            continue
        Wm = W * mask
        tot = Wm @ T
        cor = np.einsum("be,mec->bmc", Wm, C)
        res[name] = {"ba": bacc(tot[:, None, :], cor),
                     "point": bacc((T * mask[:, None]).sum(0)[None], (C * mask[None, :, None]).sum(1))}
    zs = [i for i, m in enumerate(models) if m["kind"] == "zeroshot"]
    contrasts = {}

    def put(label, g1, g0):
        for name in res:
            dif = res[name]["ba"][:, g1].mean(1) - res[name]["ba"][:, g0].mean(1)
            pt = float(res[name]["point"][g1].mean() - res[name]["point"][g0].mean())
            lab = "pooled" if name == "pooled" else "storey-2"
            contrasts[f"{label}, {lab} BA"] = {"difference": round(pt, 4), "ci_elements": ci(dif),
                                               "share_resamples_above_0": round(float((dif > 0).mean()), 4)}

    for z in zs:
        zt = models[z]["arm"]
        for fam in SC.FAMILIES:
            g = [i for i, m in enumerate(models) if m["kind"] == "trained" and m["family"] == fam]
            if not g:
                continue
            put(f"{fam} mean over {len(g)} arms - zero-shot {zt}", g, [z])
            for i in g:
                put(f"{fam} {models[i]['arm']} - zero-shot {zt}", [i], [z])
    for a in zs:
        for b in zs:
            if a < b:
                put(f"zero-shot {models[a]['arm']} - zero-shot {models[b]['arm']}", [a], [b])
    table = [dict(m, **{name: round(float(res[name]["point"][i]), 4) for name in res}) for i, m in enumerate(models)]
    return {"format": "lockin-zs-ci/1", "tests": tests, "variant": variant, "crops": len(crops),
            "elements": {t: int((st_of_e == t).sum()) for t in tests},
            "bootstrap": {"resamples": boot, "seed": SEED, "unit": "element, within storey"},
            "zero_shot_models": [models[z]["arm"] for z in zs], "contrasts": contrasts, "models": table}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tests", default="bim_s1,bim_s2,bim_s3")
    ap.add_argument("--variant", choices=("window", "mask"), default="window")
    ap.add_argument("--out", required=True, help="output stem under work/out/samedata/lockin/ (no overwrite)")
    a = ap.parse_args(argv)
    out = os.path.join(OUT, a.out + ".json")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    res = run(SC.TEST, a.tests.split(","), ZS_TAGS, a.variant)
    if not res["zero_shot_models"]:
        raise SystemExit("no complete zero-shot prediction set for this variant")
    with open(out, "xb") as fh:
        fh.write((json.dumps(res, indent=1) + "\n").encode("utf-8"))
    for k, v in res["contrasts"].items():
        if " mean over " in k or k.startswith("zero-shot") or "vlm isaac_varied " in k:
            print(k, v)
    print(f"{len(res['models'])} models, {res['crops']} crops; {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
