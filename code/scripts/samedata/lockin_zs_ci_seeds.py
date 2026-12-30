"""Seed-averaged paired element bootstrap against the zero-shot baseline (night 20 Dec 2026): for each family, the
mean balanced accuracy over its ten arms and over the available seeds (pred3_<family>.json = seed 0,
pred3_<family>_seed<s>.json), and for the VLM the Isaac Sim varied-light arm over its seeds, minus the zero-shot
window model; same resamples and rules as lockin_zs_ci.py / realtest_cluster_ci.py (window variant only, as the
extra seeds are window only).

  python -B scripts/samedata/lockin_zs_ci_seeds.py --out zs_ci_s123_seeds
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lockin_zs_ci as Z                                     # noqa: E402
import realtest_score3 as SC                                  # noqa: E402

SEEDS = (0, 1, 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tests", default="bim_s1,bim_s2,bim_s3")
    ap.add_argument("--zs", default="qwen25vl7b")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = os.path.join(Z.OUT, a.out + ".json")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    tests, root = a.tests.split(","), SC.TEST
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
    models, C = [], []

    def add(tag, preds, zero_shot):
        p = np.array([Z.pred_index(preds[c[0]][c[1]]) if zero_shot else int(np.argmax(preds[c[0]][c[1]]))
                      for c in crops])
        Ce = np.zeros((E, 3))
        np.add.at(Ce, (e_of, y), (p == y).astype(float))
        models.append(tag)
        C.append(Ce)

    have = {}
    for fam in SC.FAMILIES:
        for s in SEEDS:
            name = f"pred3_{fam}.json" if s == 0 else f"pred3_{fam}_seed{s}.json"
            files = {t: os.path.join(root, t, name) for t in tests}
            if not all(os.path.exists(f) for f in files.values()):
                continue
            P = {t: json.load(open(f, encoding="utf-8"))["pred"] for t, f in files.items()}
            arms = sorted(P[tests[0]])
            have.setdefault(fam, {})[s] = arms
            for arm in arms:
                add((fam, s, arm), {t: P[t][arm] for t in tests}, False)
    zf = {t: os.path.join(root, t, f"pred3_zs_{a.zs}.json") for t in tests}
    Pz = {t: json.load(open(f, encoding="utf-8"))["pred"] for t, f in zf.items()}
    zarm = sorted(Pz[tests[0]])[0]
    add(("zs", 0, a.zs), {t: Pz[t][zarm] for t in tests}, True)
    C = np.stack(C)
    rng = np.random.default_rng(Z.SEED)
    W = np.zeros((Z.BOOT, E))
    for t in tests:
        idx = np.flatnonzero(st_of_e == t)
        for b in range(Z.BOOT):
            W[b] += np.bincount(rng.choice(idx, len(idx)), minlength=E)
    zi = len(models) - 1
    res = {}
    for name, mask in (("pooled", np.ones(E)), ("storey-2", (st_of_e == "bim_s2").astype(float))):
        Wm = W * mask
        tot = Wm @ T
        cor = np.einsum("be,mec->bmc", Wm, C)
        ba = Z.bacc(tot[:, None, :], cor)
        point = Z.bacc((T * mask[:, None]).sum(0)[None], (C * mask[None, :, None]).sum(1))
        groups = {}
        for fam, seeds in have.items():
            if len({tuple(v) for v in seeds.values()}) == 1:          # same arms in every seed
                g = [i for i, m in enumerate(models) if m[0] == fam]
                groups[f"{fam} mean over arms and seeds {sorted(seeds)}"] = g
            for s in seeds:
                groups[f"{fam} seed {s} mean over arms"] = [i for i, m in enumerate(models) if m[:2] == (fam, s)]
        vs = [i for i, m in enumerate(models) if m[0] == "vlm" and m[2] == "isaac_varied"]
        if vs:
            groups[f"vlm isaac_varied mean over seeds {[models[i][1] for i in vs]}"] = vs
        res[name] = {}
        for lab, g in groups.items():
            dif = ba[:, g].mean(1) - ba[:, zi]
            res[name][lab] = {"mean_ba": round(float(point[g].mean()), 4),
                              "difference_vs_zero_shot": round(float(point[g].mean() - point[zi]), 4),
                              "ci_elements": Z.ci(dif), "share_resamples_above_0": round(float((dif > 0).mean()), 4)}
        res[name]["zero-shot"] = {"mean_ba": round(float(point[zi]), 4)}
    doc = {"format": "lockin-zs-ci-seeds/1", "tests": tests, "zero_shot": a.zs, "variant": "window",
           "bootstrap": {"resamples": Z.BOOT, "seed": Z.SEED, "unit": "element, within storey"},
           "seeds_found": {f: sorted(s) for f, s in have.items()}, "results": res}
    with open(out, "xb") as fh:
        fh.write((json.dumps(doc, indent=1) + "\n").encode("utf-8"))
    for name in res:
        for k, v in res[name].items():
            print(name, "|", k, v)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
