"""CMP 728: label-free sim-to-real domain gap per randomization arm in DINOv2 space (protocol D14, exploratory).

Uses no label and no image, only the frozen 768-d features: work/out/cmp728/features/sim_<arm>.npz (all simulator
crops of the arm, train and val) and real_noise.npz (the 300 primary real crops, each unique). Three measures, each
with a percentile bootstrap over real crops (B = 1000, seed 0), sim fixed per draw by a seeded subsample:
1. Linear domain classifier: logistic regression (C = 1, class_weight balanced, standardised inputs) separating the
   arm's crops (a seeded subsample of 3,000) from the real crops, 5-fold stratified cross-validated ROC-AUC. Lower =
   the classifier finds the domains harder to tell apart = smaller gap. 0.5 is indistinguishable.
2. Fréchet distance between Gaussian fits after a 64-component PCA fitted on the pooled features of all arms plus
   real (a 768-d covariance of 300 real crops would be singular).
3. RBF-kernel MMD^2 (unbiased) on the same PCA-64 space, bandwidth = median pairwise distance of the pooled sample.
Also: the mean cosine similarity of each real crop to its nearest simulator crop of the arm.
Output: work/out/cmp728/analysis/domain_gap.json. This is EXPLORATORY (not a pre-registered hypothesis test).

CLI: python -B scripts/cmp728/domain_gap.py
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FEAT = os.path.join(ROOT, "work", "out", "cmp728", "features")
OUT = os.path.join(ROOT, "work", "out", "cmp728", "analysis")
ARMS = ("plain", "appearance", "clutter")
N_SIM = 3000
B = 1000
SEED = 0


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(name):
    p = os.path.join(FEAT, name + ".npz")
    d = np.load(p, allow_pickle=False)
    return d["feats"].astype(np.float64), sha256_file(p)


def frechet(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def mmd2_unbiased(x, y, gamma):
    def k(a, b):
        d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return np.exp(-gamma * np.maximum(d, 0))
    m, n = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    np.fill_diagonal(kxx, 0)
    np.fill_diagonal(kyy, 0)
    return float(kxx.sum() / (m * (m - 1)) + kyy.sum() / (n * (n - 1)) - 2 * kxy.mean())


def domain_auc(sim, real, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    X = np.vstack([sim, real])
    y = np.r_[np.zeros(len(sim)), np.ones(len(real))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")
    return float(roc_auc_score(y, p[:, 1]))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    real, real_sha = load("real_noise")
    sims, shas = {}, {"real_noise": real_sha}
    for a in ARMS:
        f, s = load("sim_" + a)
        idx = np.sort(rng.choice(len(f), min(N_SIM, len(f)), replace=False))   # the same rule for every arm
        sims[a], shas["sim_" + a] = f[idx], s
    from sklearn.decomposition import PCA
    pooled = np.vstack([sims[a] for a in ARMS] + [real])
    pca = PCA(64, random_state=SEED).fit(pooled)
    P = {a: pca.transform(sims[a]) for a in ARMS}
    R = pca.transform(real)
    pz = np.vstack([P[a] for a in ARMS] + [R])
    sub = pz[rng.choice(len(pz), 2000, replace=False)]
    d = np.sqrt(np.maximum((sub * sub).sum(1)[:, None] + (sub * sub).sum(1)[None] - 2 * sub @ sub.T, 0))
    gamma = 1.0 / (2 * np.median(d[d > 0]) ** 2)
    res = {"note": "EXPLORATORY, label-free; features only", "n_real": int(len(real)), "n_sim_per_arm": N_SIM,
           "pca_components": 64, "pca_explained": float(pca.explained_variance_ratio_.sum()), "gamma": gamma,
           "inputs_sha256": shas, "script_sha256": sha256_file(os.path.abspath(__file__)), "arms": {}}
    for a in ARMS:
        nrm = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)
        nn_cos = float((nrm(real) @ nrm(sims[a]).T).max(1).mean())
        point = {"domain_auc": domain_auc(sims[a], real, SEED), "frechet_pca64": frechet(P[a], R),
                 "mmd2_rbf_pca64": mmd2_unbiased(P[a][:1500], R, gamma), "nn_cosine_real_to_sim": nn_cos}
        boots = {"frechet_pca64": [], "mmd2_rbf_pca64": []}
        for b in range(B):
            ri = rng.integers(0, len(R), len(R))
            boots["frechet_pca64"].append(frechet(P[a], R[ri]))
            if b < 200:
                boots["mmd2_rbf_pca64"].append(mmd2_unbiased(P[a][:1500], R[ri], gamma))
        point["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()}
        res["arms"][a] = point
        print(a, json.dumps(point))
    with open(os.path.join(OUT, "domain_gap.json.tmp"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(os.path.join(OUT, "domain_gap.json.tmp"), os.path.join(OUT, "domain_gap.json"))


if __name__ == "__main__":
    main()
