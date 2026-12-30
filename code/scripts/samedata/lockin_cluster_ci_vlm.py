"""Companion of realtest_cluster_ci.py (night 20 Dec 2026): the same element bootstrap and resamples, with the
mask - window and Isaac - 2.5-D contrasts for all three families (the VLM family added).

Original docstring follows.
Element-level (cluster) bootstrap for the three-class real test: resample building elements, not crops.

Several crops show the same column, so crop-level intervals are too narrow. Elements are resampled with replacement
within each storey (2,000 resamples, seed 0); all models see the same resamples, so differences are paired. Labels and
predictions are read as in realtest_score3.py (last answer per crop; hatali and belirsiz left out; argmax of pred3).

  python -B scripts/samedata/lockin_cluster_ci_vlm.py --tests bim_s1,bim_s2,bim_s3 --out cluster_ci_s123_vlm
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

BOOT, SEED = 2000, 0


def ci(v):
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def bacc(tot, cor):
    """tot (..., 3) crops per true class, cor (..., 3) correct per class -> mean recall over present classes."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(tot > 0, cor / np.maximum(tot, 1), np.nan)
    return np.nanmean(r, axis=-1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tests", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tests = a.tests.split(",")
    out_path = os.path.join(SC.TEST, a.out + ".json")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists")
    crops = []                                                    # (test, code, class index, element key)
    for t in tests:
        lab = SC.labels_of(os.path.join(SC.TEST, t))
        rows = json.load(open(os.path.join(SC.TEST, t, "rows.json"), encoding="utf-8"))["rows"]
        for r in rows:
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
    models, C = [], []
    for v in SC.VARIANTS:
        for fam in SC.FAMILIES:
            preds = {}
            for t in tests:
                d = os.path.join(SC.TEST, t if v == "window" else f"{t}_{v}")
                f = os.path.join(d, f"pred3_{fam}.json" if v == "window" else f"pred3_{fam}_{v}.json")
                if os.path.exists(f):
                    preds[t] = json.load(open(f, encoding="utf-8"))["pred"]
            if len(preds) < len(tests):
                continue
            for arm in sorted(preds[tests[0]]):
                p = np.array([int(np.argmax(preds[c[0]][arm][c[1]])) for c in crops])
                Ce = np.zeros((E, 3))
                np.add.at(Ce, (e_of, y), (p == y).astype(float))
                models.append({"variant": v, "family": fam, "arm": arm})
                C.append(Ce)
    C = np.stack(C)                                                # (models, E, 3)
    rng = np.random.default_rng(SEED)
    W = np.zeros((BOOT, E))
    for t in tests:
        idx = np.flatnonzero(st_of_e == t)
        for b in range(BOOT):
            W[b] += np.bincount(rng.choice(idx, len(idx)), minlength=E)
    s2 = (st_of_e == "bim_s2").astype(float)
    res = {}
    for name, mask in (("pooled", np.ones(E)), ("bim_s2", s2)):
        Wm = W * mask
        tot = Wm @ T                                               # (B, 3)
        cor = np.einsum("be,mec->bmc", Wm, C)                      # (B, models, 3)
        ba = bacc(tot[:, None, :], cor)                            # (B, models)
        point = bacc((T * mask[:, None]).sum(0)[None], (C * mask[None, :, None]).sum(1))
        rec_dk = np.where(tot[:, None, 0] > 0, cor[:, :, 0] / np.maximum(tot[:, None, 0], 1), np.nan)
        res[name] = {"ba": ba, "point": point, "rec_dk": rec_dk,
                     "rec_dk_point": (C[:, :, 0] * mask).sum(1) / max((T[:, 0] * mask).sum(), 1)}
    table = []
    for i, m in enumerate(models):
        row = dict(m)
        for name in res:
            row[name] = {"balanced_accuracy": round(float(res[name]["point"][i]), 4),
                         "balanced_accuracy_ci_elements": ci(res[name]["ba"][:, i])}
        row["bim_s2"]["dokulmus_recall"] = round(float(res["bim_s2"]["rec_dk_point"][i]), 4)
        row["bim_s2"]["dokulmus_recall_ci_elements"] = ci(res["bim_s2"]["rec_dk"][:, i])
        table.append(row)

    def group(fam, v, arms=None):
        return [i for i, m in enumerate(models) if m["family"] == fam and m["variant"] == v
                and (arms is None or m["arm"] in arms)]

    contrasts = {}
    for fam in ("dino", "jepa", "vlm"):
        for v in ("tight", "mask"):
            if not group(fam, v):
                continue
            for name in ("bim_s2", "pooled"):
                g1, g0 = group(fam, v), group(fam, "window")
                dif = res[name]["ba"][:, g1].mean(1) - res[name]["ba"][:, g0].mean(1)
                pt = float(res[name]["point"][g1].mean() - res[name]["point"][g0].mean())
                contrasts[f"{fam} {v} - window, {name} BA (mean over arms)"] = {
                    "difference": round(pt, 4), "ci_elements": ci(dif), "share_resamples_above_0": round(float(
                        (dif > 0).mean()), 4)}
    isaac = {m["arm"] for m in models if m["arm"].startswith("isaac")}
    s25 = {m["arm"] for m in models if m["arm"].startswith("sim25d")}
    for fam in ("dino", "jepa", "vlm"):
        for v in ("window", "mask"):
            for name in ("pooled", "bim_s2"):
                g1, g0 = group(fam, v, isaac), group(fam, v, s25)
                dif = res[name]["ba"][:, g1].mean(1) - res[name]["ba"][:, g0].mean(1)
                pt = float(res[name]["point"][g1].mean() - res[name]["point"][g0].mean())
                contrasts[f"{fam} {v}: Isaac arms - 2.5-D arms, {name} BA"] = {
                    "difference": round(pt, 4), "ci_elements": ci(dif), "share_resamples_above_0": round(float(
                        (dif > 0).mean()), 4)}
    n_el = {t: int((st_of_e == t).sum()) for t in tests}
    n_el_dk_s2 = int(((st_of_e == "bim_s2") & (T[:, 0] > 0)).sum())
    out = {"format": "realtest-cluster-ci/1+vlm", "tests": tests, "crops": len(crops), "elements": n_el,
           "bim_s2_elements_with_dokulmus": n_el_dk_s2, "bootstrap": {"resamples": BOOT, "seed": SEED,
                                                                       "unit": "element, within storey"},
           "contrasts": contrasts, "models": table}
    with open(out_path, "xb") as fh:
        fh.write((json.dumps(out) + "\n").encode("utf-8"))
    print(f"{len(models)} models, {len(crops)} crops, elements {n_el}, storey-2 elements with dokulmus {n_el_dk_s2}; "
          f"{out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
