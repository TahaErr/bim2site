"""Lock-in protocol v1, section 4: the sim-real gap in DINOv2 feature space (docs/superpowers/specs/
2026-12-20-lockin-protocol.md, written before any of these results).

Commands
  embed --set simval|real [--arm A] [--device cuda|cpu] [--limit N] [--model vitb14|vits14] [--batch B]
      Features of the 1,500 held-out simulator crops of each arm (work/out/samedata/robot/simval/<arm>/rows.json) or
      of the 600 real window crops of the 11 Nov test (the three storey folders' rows.json under realtest/), saved
      with their row keys to work/out/samedata/lockin/simreal/feat_<set>[_<arm>][_vits14].npz. A run with --limit N
      embeds the first N rows only and writes feat_..._limit<N>_<device>.npz, which gap never reads.
  verify --file F
      The ten arms' seed-0 DINO heads (window variant) applied to a real feature file and compared with the stored
      predictions (realtest/<storey folder>/pred3_dino.json): shows that the features are the ones the heads were
      scored on. Prints only, writes nothing.
  gap [--allow-missing-vits14]
      The gap measures and their Spearman correlations with the real balanced accuracy
      -> work/out/samedata/lockin/simreal_gap.json. Refuses to run without the ViT-S/14 feature files (the
      protocol's literal space, R1) unless --allow-missing-vits14 is given; the file then records the gap.

Rulings (where the protocol is silent or unclear; chosen as a careful reviewer would want, fixed before any result;
revised on 20 Dec after a code review, still before any gap result: R1, R4, R7, R8 and the Fixes in the report)
R1 Features. The protocol names "DINOv2 ViT-S/14 CLS (arm5.embed "dino")", but arm5.embed "dino" is p2_head.embed:
   DINOv2 ViT-B/14, the CLS token concatenated with the mean patch token (768 + 768), the crop resized to 392 x 518,
   ImageNet normalisation, fp32. The two halves of the sentence disagree, so both are run and both are primary:
   space "vitb14" (main) is exactly the 1,536-d feature the DINO heads were trained and scored on, so the gap is
   measured where the classifier works; space "vits14_cls" is the protocol's literal wording, DINOv2 ViT-S/14 CLS
   (384-d, the same resize and normalisation, the local checkpoint dinov2_vits14_pretrain.pth), from its own
   required embed pass (--model vits14). Each space has its own primary block and Holm family (R8). A third,
   secondary space is the CLS half of the ViT-B/14 vector (768-d, no extra pass). The JSON field
   protocol_deviation quotes the protocol wording and this ruling.
R2 Device. --device cuda with the main model calls p2_head.load_dino and p2_head.embed, the exact call inside
   arm5.embed (the model loaded once for all arms). --device cpu runs a line-by-line copy of p2_head.embed with the
   device as a parameter (tested equal to p2_head.embed on CPU); it is meant for smoke runs, the full run is on cuda.
R3 Real set. Main: all 600 real window crops, as the protocol says (the gap is label-free, and the crops the user
   marked hatali are real site images too). Secondary: the 521 crops labelled dokulmus, kalipta or filiz (last
   answer), the set the accuracies are computed on.
R4 Frechet distance. Main: in a 64-component PCA space fitted (random_state 0) on the pooled features of all ten arms
   plus the 600 real crops, as the precedent scripts/cmp728/domain_gap.py (521 to 600 real crops, at least 4 per
   dimension). Secondary: in the full feature space. The trace term is computed as tr((S1^1/2 S2 S1^1/2)^1/2) from
   symmetric eigendecompositions (exact also for singular covariances, no complex round-off as with scipy's sqrtm).
   Covariances with ddof 1. Interval: the precedent's percentile bootstrap over real crops is biased upward for the
   Frechet distance: duplicated crops shrink the resampled covariance's rank, and the interval can lie wholly above
   its own point estimate (a review found this on Gaussians; the test suite shows it). It is replaced by two-sample
   half-sampling: D = 1,000 draws of half the sim crops and half the real crops without replacement (numpy
   default_rng(0), re-seeded per arm so every arm gets the same index draws, a paired design; sim rows are aligned
   by crop code across arms). For a statistic with variance c/n, the spread of the half-sample values equals the
   spread of the full-sample value (c (1/m - 1/n) = c/n for m = n/2), so the interval is the point estimate plus the
   2.5 and 97.5 percentiles of (half-sample value - mean half-sample value); it covers the expected distance at the
   sample sizes used (coverage 0.93 to 0.99 of nominal 0.95 on Gaussians in 16 and 64 dimensions with 100 to 600
   real crops, flat and decaying spectra) and contains the point estimate. It does not remove the plug-in
   estimator's finite-sample upward bias, which is the same for every arm at the same sample sizes to first order.
   Two diagnostics are stored: half_minus_point (the mean half-sample value minus the point; under the usual 1/n bias
   it estimates the point's own bias) and debiased = 2 point - mean half-sample value (a two-point extrapolation to
   infinite samples, as Chong and Forsyth 2020 do for FID), given only when both halves exceed the dimension
   (otherwise None). The debiased main distance enters the correlations as a secondary gap (fd_pca_debiased).
R5 KID. Kernel k(x, y) = (x.y / d + 1)^3 (Binkowski et al. 2018), d the space's dimension; the unbiased MMD^2 of each
   subset, 100 subsets of 300 sim and 300 real crops drawn without replacement (numpy default_rng(0), re-seeded per
   arm so every arm gets the same index draws; the sim rows are aligned by crop code across arms); the mean and the
   SD over the subsets. In the full feature space (KID is unbiased in any dimension).
R6 Domain classifier AUC. The precedent's classifier unchanged: StandardScaler + LogisticRegression(C = 1,
   class_weight balanced, max_iter 3000), StratifiedKFold(5, shuffle, random_state 0), the ROC-AUC of the pooled
   out-of-fold probabilities (main, full feature space) and the five fold AUCs. The precedent saturated at 1.0 on the
   first site; an AUC that is constant over the arms gives no Spearman and is reported as such. Secondary: the same
   classifier on the PCA-64 features, and the precedent's mean cosine similarity of each real crop to its nearest sim
   crop of the arm (higher = smaller gap).
R7 Per class. The arm's sim crops of class c (500) against the real crops the user labelled c (last answer; 100 to
   228 crops per class). Main: the Frechet distance in the first 16 components of the same PCA fit (fd_pca16): with
   100 real formwork crops a 64-d covariance has fewer crops than dimensions in every half-sample, and its point
   estimate is mostly finite-sample bias; 16 dimensions keep at least 6 crops per dimension. Secondary: the PCA-64
   distance (fd_pca) and the full-space distance (fd_full). Intervals and diagnostics as in R4 (half-sampling of the
   class's sim and real crops), and the mean of each distance over the three classes. The real classes are
   storey-bound (each storey shows one or two states), so a per-class distance also carries storey differences.
R8 Accuracy and correlation. The arm's pooled balanced accuracy of the seed-0 models, window variant, per family
   (dino, jepa, vlm), from work/out/samedata/realtest/scores3_s123.json (its "models" entries with variant "window",
   n = 521). Spearman rho over the ten arms (average ranks for ties) with scipy's p and an exact two-sided permutation
   p over all 10! orderings. Expected sign: negative for the distances, KID and AUC (a larger gap, a lower accuracy),
   positive for the cosine. Secondary: each per-class distance against the arms' recall of that class. Primary
   tests: all 600 real crops, FD-PCA64, KID and AUC x three families, nine tests per primary space (R1), each block
   with Holm-adjusted exact p over its planned family of nine. The family size is fixed at nine: a test that is
   undefined (a gap constant over the arms, e.g. an AUC of 1.0 for every arm) counts as p = 1 in the step-down and is
   shown as None, so it never makes the other adjustments milder; family_size and undefined_tests are stored. A
   third Holm block over both spaces' eighteen tests is the strictest reading. The ten arms are five simulator
   conditions with and without site objects, not ten independent draws; the correlations are exploratory.
R9 Outputs are never overwritten: an existing feature file is skipped with a message (an interrupted run resumes),
   an existing gap file stops the run, and so do missing feature files of either primary space (unless
   --allow-missing-vits14). A full embed or gap run appends one line to LOG.md (paths.log_line).
R10 Threads. BLAS (threadpoolctl) and torch CPU threads default to 1 (--threads): with the COLMAP mappers on the CPU,
   multi-threaded MKL ran small matrix work 10 to 100 times slower than one thread (measured 20 Dec). The thread count
   changes no result beyond floating-point round-off.

Run from the project root (the GPU steps by the main session, one at a time; all four embed passes are required):
  PYTHONIOENCODING=utf-8 KMP_DUPLICATE_LIB_OK=TRUE python -B scripts/samedata/lockin_simreal.py embed --set simval \
      --device cuda
  ... embed --set real --device cuda
  ... embed --set simval --device cuda --model vits14
  ... embed --set real --device cuda --model vits14
  ... verify --file work/out/samedata/lockin/simreal/feat_real.npz
  CUDA_VISIBLE_DEVICES=-1 ... gap
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import realtest_score3 as S  # noqa: E402  (frozen scorer, imported read-only)

PROTOCOL = "docs/superpowers/specs/2026-12-20-lockin-protocol.md"
SAMEDATA = os.path.join(REPO, "work", "out", "samedata")
SIMVAL = os.path.join(SAMEDATA, "robot", "simval")
REALTEST = S.TEST
SCORES = os.path.join(REALTEST, "scores3_s123.json")
FEAT_DIR = os.path.join(SAMEDATA, "lockin", "simreal")
GAP_OUT = os.path.join(SAMEDATA, "lockin", "simreal_gap.json")
TESTS = ("bim_s1", "bim_s2", "bim_s3")
ARMS = ("sim25d", "sim25d_nosite", "browser", "browser_nosite", "isaac_varied", "isaac_varied_nosite",
        "isaac_single", "isaac_single_nosite", "isaac_even", "isaac_even_nosite")
NAMES = {"sim25d": "2,5-B", "browser": "Tarayıcı", "isaac_varied": "Isaac Sim, çeşitli ışık",
         "isaac_single": "Isaac Sim, tek ışık", "isaac_even": "Isaac Sim, eşit ışık"}
NAMES.update({a + "_nosite": NAMES[a] + ", şantiye öğeleri yok" for a in list(NAMES)})
CLASSES = tuple(S.CLASSES)
FAMILIES = ("dino", "jepa", "vlm")
MODELS = {"vitb14": {"hub": "dinov2_vitb14", "ckpt": "dinov2_vitb14_pretrain.pth", "dim": 1536,
                     "features": "CLS + mean patch token (x_norm), 392x518, ImageNet normalisation"},
          "vits14": {"hub": "dinov2_vits14", "ckpt": "dinov2_vits14_pretrain.pth", "dim": 384,
                     "features": "CLS token (x_norm), 392x518, ImageNet normalisation"}}
# (space, model files, feature columns, role): "main" and "protocol" are the two primary spaces (R1)
SPACES = (("vitb14", "vitb14", None, "main"), ("vitb14_cls", "vitb14", (0, 768), "secondary"),
          ("vits14_cls", "vits14", None, "protocol"))
MAIN_SPACE, PROTOCOL_SPACE = "vitb14", "vits14_cls"
N_PCA, N_PCA_CLASS, KID_SUBSETS, KID_SIZE, DRAWS, SEED, THREADS = 64, 16, 100, 300, 1000, 0, 1
EXACT_MAX_N, PERM_RANDOM = 10, 100_000
GAPS = ("fd_pca", "fd_pca_debiased", "fd_full", "kid", "auc", "auc_pca", "nn_cosine")
PRIMARY_GAPS = ("fd_pca", "kid", "auc")
SIGN = {"fd_pca": "-", "fd_pca_debiased": "-", "fd_full": "-", "kid": "-", "auc": "-", "auc_pca": "-",
        "nn_cosine": "+"}
CLASS_FDS = ("fd_pca16", "fd_pca", "fd_full")
PROTOCOL_TEXT = 'Features: DINOv2 ViT-S/14 CLS (arm5.embed "dino").'
FD_INTERVAL = ("two-sample half-sampling: D draws of half the sim and half the real crops without replacement, "
               "default_rng(seed) per arm (paired draws); interval = point + 2.5/97.5 percentiles of (half value - "
               "mean half value); covers the expected distance at the sample sizes used, finite-sample bias kept; "
               "debiased = 2 point - mean half value when both halves exceed the dimension")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(data)


# ------------------------------------------------------------------------------------------------------- rows
def rows_of(set_: str, arm: str | None = None) -> tuple[list, list, str]:
    """(keys, paths, rows files) of a set: simval keys are crop codes, real keys '<storey folder>/<code>'."""
    if set_ == "simval":
        f = os.path.join(SIMVAL, arm, "rows.json")
        rows = json.load(open(f, encoding="utf-8"))["rows"]
        return [r["code"] for r in rows], [r["path"] for r in rows], [f]
    keys, paths, files = [], [], []
    for t in TESTS:
        f = os.path.join(REALTEST, t, "rows.json")
        files.append(f)
        for r in json.load(open(f, encoding="utf-8"))["rows"]:
            keys.append(f"{t}/{r['code']}")
            paths.append(r["path"])
    return keys, paths, files


def sim_labels(arm: str) -> list:
    rows = json.load(open(os.path.join(SIMVAL, arm, "rows.json"), encoding="utf-8"))["rows"]
    return [r["label"] for r in rows]


def real_labels(keys: list) -> list:
    """The user's last answer per real key ('' when a crop has none)."""
    lab = {t: S.labels_of(os.path.join(REALTEST, t)) for t in TESTS}
    out = []
    for k in keys:
        t, code = k.split("/", 1)
        out.append(lab[t].get(code, ""))
    return out


def feat_path(set_: str, arm: str | None, model: str, limit: int | None = None, device: str = "cuda") -> str:
    name = "feat_" + set_ + (f"_{arm}" if arm else "") + ("" if model == "vitb14" else f"_{model}")
    if limit:
        name += f"_limit{limit}_{device}"
    return os.path.join(FEAT_DIR, name + ".npz")


def save_feats(path: str, keys: list, paths: list, feats: np.ndarray, meta: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as fh:
        np.savez(fh, keys=np.array(keys), paths=np.array(paths), feats=np.asarray(feats, np.float32),
                 meta=np.array(json.dumps(meta)))


def load_feats(path: str) -> tuple[list, np.ndarray, dict]:
    z = np.load(path, allow_pickle=False)
    return z["keys"].tolist(), z["feats"].astype(np.float64), json.loads(str(z["meta"]))


# ------------------------------------------------------------------------------------------------- embedding
def load_model(model: str, device: str):
    """The DINOv2 model from the local torch-hub copy (never downloaded)."""
    import p2_head as H
    if model == "vitb14" and device == "cuda":
        return H.load_dino()                                     # the exact call inside arm5.embed
    import p2_common as C
    import torch
    m = MODELS[model]
    ckpt = C.DINO_CKPT.parent / m["ckpt"]
    if not (C.DINO_HUB / "hubconf.py").is_file() or not ckpt.is_file():
        raise FileNotFoundError(f"no local {m['hub']} ({C.DINO_HUB}, {ckpt}); downloads are not allowed")
    net = torch.hub.load(str(C.DINO_HUB), m["hub"], source="local", pretrained=False)
    net.load_state_dict(torch.load(str(ckpt), map_location="cpu"), strict=True)
    return net.eval().to(device)


def embed_replica(model, paths: list, device: str, batch: int = 16, cls_only: bool = False) -> np.ndarray:
    """p2_head.embed line by line, with the device as a parameter (and the CLS token alone for ViT-S/14)."""
    import p2_common as C
    import torch
    from PIL import Image
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            ims = []
            for p in paths[s:s + batch]:
                with Image.open(p) as im:
                    im = im.convert("RGB").resize(C.DINO_WH, Image.BICUBIC)
                ims.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
            x = (torch.stack(ims).to(device) - mean) / std
            f = model.forward_features(x)
            if cls_only:
                out.append(f["x_norm_clstoken"].float().cpu().numpy())
            else:
                out.append(torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1).float().cpu().numpy())
    return np.concatenate(out, 0)


def embed_paths(net, paths: list, model: str, device: str, batch: int) -> tuple[np.ndarray, str]:
    if model == "vitb14" and device == "cuda":
        import p2_head as H
        return H.embed(net, paths), "p2_head.embed(p2_head.load_dino(), paths) = arm5.embed('dino', paths)"
    return (embed_replica(net, paths, device, batch, cls_only=model == "vits14"),
            f"lockin_simreal.embed_replica (copy of p2_head.embed) on {device}")


def cmd_embed(set_: str, arm: str | None, device: str, limit: int | None, model: str, batch: int,
              threads: int = THREADS) -> None:
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but not available")
    torch.set_num_threads(max(1, threads))
    if set_ == "real" and arm:
        raise SystemExit("--arm goes with --set simval only")
    jobs = [None] if set_ == "real" else ([arm] if arm else list(ARMS))
    net, wrote = None, []
    for a in jobs:
        path = feat_path(set_, a, model, limit, device)
        if os.path.exists(path):
            print(f"{path} exists, left as it is", flush=True)
            continue
        keys, paths, files = rows_of(set_, a)
        if limit:
            keys, paths = keys[:limit], paths[:limit]
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            raise SystemExit(f"{len(missing)} crops missing, e.g. {missing[0]}")
        if net is None:
            net = load_model(model, device)
        t0 = time.time()
        X, call = embed_paths(net, paths, model, device, batch)
        if X.shape != (len(keys), MODELS[model]["dim"]) or not np.isfinite(X).all():
            raise SystemExit(f"bad features {X.shape} for {path}")
        meta = {"format": "lockin-simreal-feat/1", "protocol": PROTOCOL, "set": set_, "arm": a, "model": model,
                "hub": MODELS[model]["hub"], "features": MODELS[model]["features"], "call": call, "device": device,
                "dim": int(X.shape[1]), "n": len(keys), "limit": limit,
                "rows_files": {os.path.relpath(f, REPO).replace("\\", "/"): sha256_file(f) for f in files},
                "torch": torch.__version__, "seconds": round(time.time() - t0, 1),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        save_feats(path, keys, paths, X, meta)
        wrote.append(a or "real")
        print(f"embed {set_} {a or ''} {model} {device}: {X.shape} in {meta['seconds']} s -> {path}", flush=True)
    if wrote and not limit:
        log(f"lockin_simreal embed {set_} {model} {device}: {len(wrote)} feature file(s) "
            f"({', '.join(wrote)}) -> work/out/samedata/lockin/simreal/")


def log(text: str) -> None:
    sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))
    import paths
    paths.log_line(text)


def cmd_verify(path: str) -> dict:
    """The DINO heads of the ten arms on a real feature file against the stored pred3_dino.json probabilities."""
    import joblib
    import arm5 as A5
    keys, X, meta = load_feats(path)
    if meta["set"] != "real" or meta["model"] != "vitb14":
        raise SystemExit("verify takes a real feature file of the main model (vitb14)")
    stored = {t: json.load(open(os.path.join(REALTEST, t, "pred3_dino.json"), encoding="utf-8"))["pred"]
              for t in TESTS}
    worst, agree, total = 0.0, 0, 0
    for arm in ARMS:
        clf = joblib.load(os.path.join(A5.head_dir(arm, "dino", ""), "head.joblib"))
        P = clf.predict_proba(X)
        P = P[:, [list(clf.classes_).index(k) for k in range(len(CLASSES))]]
        for i, k in enumerate(keys):
            t, code = k.split("/", 1)
            ref = np.array(stored[t][arm][code])
            worst = max(worst, float(np.abs(P[i] - ref).max()))
            agree += int(P[i].argmax() == ref.argmax())
            total += 1
    res = {"file": path, "device": meta["device"], "rows": len(keys), "arms": len(ARMS),
           "max_abs_prob_diff": round(worst, 6), "argmax_agree": f"{agree}/{total}"}
    print(json.dumps(res), flush=True)
    return res


# ---------------------------------------------------------------------------------------------------- measures
def moments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, np.float64)
    return x.mean(0), np.atleast_2d(np.cov(x, rowvar=False, ddof=1))


def psd_sqrt(s: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((s + s.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet_stats(mu1, s1, mu2, s2, root1: np.ndarray | None = None) -> float:
    """|mu1 - mu2|^2 + tr(S1 + S2 - 2 (S1 S2)^1/2), the trace term as tr((S1^1/2 S2 S1^1/2)^1/2)."""
    r = psd_sqrt(s1) if root1 is None else root1
    m = r @ s2 @ r
    tr = float(np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum())
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr)


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    return frechet_stats(*moments(a), *moments(b))


def frechet_half(sim: np.ndarray, real: np.ndarray, draws: int, seed: int) -> dict:
    """The distance with a two-sample half-sampling 95 % interval (R4): `draws` draws of half the sim rows and half
    the real rows without replacement (default_rng(seed)); interval = point + the 2.5 and 97.5 percentiles of the
    centred half-sample values. Also the mean half-sample value minus the point (a bias diagnostic) and the debiased
    value 2 point - mean half value, the latter only when both halves have more rows than dimensions."""
    sim, real = np.asarray(sim, np.float64), np.asarray(real, np.float64)
    point = frechet(sim, real)
    out = {"value": point, "ci95": None, "ci_contains_point": None, "half_minus_point": None, "half_sd": None,
           "debiased": None}
    if not draws:
        return out
    rng = np.random.default_rng(seed)
    ns, nr, d = len(sim), len(real), sim.shape[1]
    ms, mr = ns // 2, nr // 2
    if ms < 2 or mr < 2:
        return out
    v = np.array([frechet(sim[rng.choice(ns, ms, replace=False)], real[rng.choice(nr, mr, replace=False)])
                  for _ in range(draws)])
    c = v - v.mean()
    ci = [point + float(np.percentile(c, 2.5)), point + float(np.percentile(c, 97.5))]
    out.update(ci95=ci, ci_contains_point=bool(ci[0] <= point <= ci[1]), half_minus_point=float(v.mean() - point),
               half_sd=float(v.std(ddof=1)) if draws > 1 else 0.0,
               debiased=float(2 * point - v.mean()) if min(ms, mr) > d else None)
    return out


def fd_entry(name: str, sim: np.ndarray, real: np.ndarray, draws: int, seed: int) -> dict:
    """frechet_half as flat output keys: name, name_ci95, name_ci_contains_point, name_half_minus_point, ..."""
    h = frechet_half(sim, real, draws, seed)
    return {name: r6(h["value"]), name + "_ci95": [r6(v) for v in h["ci95"]] if h["ci95"] else None,
            name + "_ci_contains_point": h["ci_contains_point"], name + "_half_minus_point": r6(h["half_minus_point"]),
            name + "_half_sd": r6(h["half_sd"]), name + "_debiased": r6(h["debiased"])}


def kid(x: np.ndarray, y: np.ndarray, subsets: int, size: int, seed: int) -> tuple[float, float, list]:
    """KID: the unbiased MMD^2 with k(a, b) = (a.b / d + 1)^3 over `subsets` draws of `size` rows of each set."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    d, m = x.shape[1], size
    if len(x) < m or len(y) < m:
        raise ValueError(f"KID subset size {m} > set size ({len(x)}, {len(y)})")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(subsets):
        a = x[rng.choice(len(x), m, replace=False)]
        b = y[rng.choice(len(y), m, replace=False)]
        kxx, kyy, kxy = (a @ a.T / d + 1) ** 3, (b @ b.T / d + 1) ** 3, (a @ b.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if subsets > 1 else 0.0, [float(v) for v in vals]


def domain_auc(sim: np.ndarray, real: np.ndarray, seed: int) -> dict:
    """The precedent's domain classifier: pooled out-of-fold ROC-AUC (real = 1) and the five fold AUCs."""
    from sklearn.base import clone
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([sim, real])
    y = np.r_[np.zeros(len(sim)), np.ones(len(real))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    oof, folds, unconverged = np.zeros(len(y)), [], 0
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = clone(clf).fit(X[tr], y[tr])
        unconverged += sum(issubclass(i.category, ConvergenceWarning) for i in w)
        oof[te] = m.predict_proba(X[te])[:, 1]
        folds.append(float(roc_auc_score(y[te], oof[te])))
    return {"auc": float(roc_auc_score(y, oof)), "folds": folds, "unconverged_folds": int(unconverged)}


def nn_cosine(sim: np.ndarray, real: np.ndarray) -> float:
    """The mean over real crops of the cosine similarity to the nearest sim crop (the precedent's measure)."""
    nrm = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True)  # noqa: E731
    return float((nrm(real) @ nrm(sim).T).max(1).mean())


# ------------------------------------------------------------------------------------------------- correlation
_PERMS: dict = {}


def _perms(n: int) -> np.ndarray:
    """All n! orderings (n <= EXACT_MAX_N) as an int8 array, else PERM_RANDOM seeded random orderings."""
    key = (n, EXACT_MAX_N, PERM_RANDOM)
    if key not in _PERMS:
        if n <= EXACT_MAX_N:
            it, parts = itertools.permutations(range(n)), []
            while True:
                chunk = list(itertools.islice(it, 400_000))
                if not chunk:
                    break
                parts.append(np.array(chunk, np.int8))
            _PERMS[key] = np.concatenate(parts, 0)
        else:
            rng = np.random.default_rng(SEED)
            _PERMS[key] = np.array([rng.permutation(n) for _ in range(PERM_RANDOM)], np.int16)
    return _PERMS[key]


def perm_p(x, y) -> tuple[float, bool]:
    """Two-sided permutation p of Spearman's rho (average ranks); exact over all orderings when n is small."""
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    xc, yc = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt((xc ** 2).sum() * (yc ** 2).sum()))
    obs = abs(float(xc @ yc) / den)
    P = _perms(len(x))
    hits = 0
    for s in range(0, len(P), 400_000):
        hits += int(np.count_nonzero(np.abs(xc[P[s:s + 400_000]] @ yc) / den >= obs - 1e-9))
    return hits / len(P), len(x) <= EXACT_MAX_N


def spearman(x, y) -> dict:
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return {"n": int(len(x)), "rho": None, "note": "missing values"}
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": int(len(x)), "rho": None, "note": "constant over the arms: no rank correlation"}
    r = spearmanr(x, y)
    p, exact = perm_p(x, y)
    return {"n": int(len(x)), "rho": round(float(r.statistic), 4), "p_scipy": round(float(r.pvalue), 5),
            ("p_exact" if exact else "p_perm"): round(p, 5)}


def holm(ps: dict) -> dict:
    """Holm step-down adjusted p for {name: p} over the planned family m = len(ps) (R8): an undefined test (None)
    counts as p = 1 in the step-down and is shown as None, so it never shrinks the family."""
    items = sorted((1.0 if p is None else float(p), k) for k, p in ps.items())
    out, run, m = {k: None for k in ps}, 0.0, len(ps)
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        if ps[k] is not None:
            out[k] = round(run, 5)
    return out


def holm_block(ps: dict) -> dict:
    return {"family_size": len(ps), "undefined_tests": sorted(k for k, p in ps.items() if p is None),
            "p_unadjusted": dict(ps), "holm_p": holm(ps)}


def primary_block(res: dict, space: str) -> dict:
    """The nine primary tests of one space (all real crops; PRIMARY_GAPS x FAMILIES) with their Holm block."""
    corr = res["spaces"][space]["real_sets"]["all"]["spearman_balanced_accuracy"]
    tests = {f"{g}/{f}": corr[g][f] for g in PRIMARY_GAPS for f in FAMILIES}
    ps = {k: t.get("p_exact", t.get("p_perm")) for k, t in tests.items()}
    return {"space": space, "real_set": "all", "tests": tests, **holm_block(ps)}


# ------------------------------------------------------------------------------------------------------ gap
def read_scores(path: str) -> tuple[dict, dict, dict]:
    """{family: {arm: balanced accuracy}}, {family: {arm: {class: recall}}} of the seed-0 window models."""
    js = json.load(open(path, encoding="utf-8"))
    acc, rec, n = {f: {} for f in FAMILIES}, {f: {} for f in FAMILIES}, set()
    for m in js["models"]:
        if m["variant"] != "window" or m["family"] not in FAMILIES:
            continue
        if m["arm"] in acc[m["family"]]:
            raise SystemExit(f"two window entries for {m['family']} {m['arm']} in {path}")
        acc[m["family"]][m["arm"]] = m["balanced_accuracy"]
        rec[m["family"]][m["arm"]] = m["recall"]
        n.add(m["n"])
    for f in FAMILIES:
        if set(acc[f]) != set(ARMS):
            raise SystemExit(f"{path}: {f} window arms {sorted(acc[f])} are not the ten arms")
    return acc, rec, {"format": js.get("format"), "tests": js.get("tests"), "n_scored": sorted(n),
                      "variant": "window", "key": "models[variant == 'window'].balanced_accuracy"}


def r6(v):
    return None if v is None else round(float(v), 6)


def nan_if_none(v):
    return np.nan if v is None else v


def analyse(sim: dict, slab: list, real: np.ndarray, rlab: list, acc: dict, rec: dict, *, n_pca: int = N_PCA,
            n_pca_class: int = N_PCA_CLASS, kid_subsets: int = KID_SUBSETS, kid_size: int = KID_SIZE,
            draws: int = DRAWS, seed: int = SEED) -> dict:
    """All measures of one feature space. sim: {arm: (n_sim, d)} with rows aligned across arms, slab their labels;
    real: (n_real, d) with the user's labels rlab ('' or a left-out value outside the scored classes)."""
    from sklearn.decomposition import PCA
    if n_pca_class > n_pca:
        raise ValueError(f"per-class components {n_pca_class} > PCA components {n_pca}")
    arms = [a for a in ARMS if a in sim]
    slab, rlab = np.array(slab), np.array(rlab)
    pca = PCA(n_pca, random_state=seed).fit(np.vstack([sim[a] for a in arms] + [real]))
    P = {a: pca.transform(sim[a]) for a in arms}
    PR = pca.transform(real)
    out = {"dim": int(real.shape[1]), "pca_components": n_pca, "pca_components_per_class": n_pca_class,
           "pca_explained": r6(pca.explained_variance_ratio_.sum()),
           "pca_explained_per_class": r6(pca.explained_variance_ratio_[:n_pca_class].sum()),
           "real_sets": {}, "per_class": {}}
    roots = {a: psd_sqrt(moments(sim[a])[1]) for a in arms}
    for name, sel in (("all", np.ones(len(real), bool)), ("scored", np.isin(rlab, CLASSES))):
        R, Rp, block = real[sel], PR[sel], {}
        for a in arms:
            k_mean, k_sd, _ = kid(sim[a], R, kid_subsets, kid_size, seed)
            auc, auc_p = domain_auc(sim[a], R, seed), domain_auc(P[a], Rp, seed)
            mu1, s1 = moments(sim[a])
            block[a] = {**fd_entry("fd_pca", P[a], Rp, draws, seed),
                        "fd_full": r6(frechet_stats(mu1, s1, *moments(R), roots[a])), "kid": r6(k_mean),
                        "kid_sd": r6(k_sd), "auc": r6(auc["auc"]), "auc_folds": [r6(v) for v in auc["folds"]],
                        "auc_unconverged_folds": auc["unconverged_folds"], "auc_pca": r6(auc_p["auc"]),
                        "auc_pca_folds": [r6(v) for v in auc_p["folds"]], "nn_cosine": r6(nn_cosine(sim[a], R))}
            print(f"  {name} {a}: " + ", ".join(f"{g} {block[a][g]}" for g in GAPS), flush=True)
        corr = {g: {f: spearman([nan_if_none(block[a][g]) for a in arms], [acc[f][a] for a in arms])
                    for f in FAMILIES} for g in GAPS}
        out["real_sets"][name] = {"n_real": int(sel.sum()), "arms": block, "spearman_balanced_accuracy": corr}
    n_real = {c: int((rlab == c).sum()) for c in CLASSES}
    n_sim = {c: int((slab == c).sum()) for c in CLASSES}
    pc = {}
    for a in arms:
        pc[a] = {}
        for c in CLASSES:
            s_sel, r_sel = slab == c, rlab == c
            if n_real[c] < 2 or n_sim[c] < 2:
                pc[a][c] = {g: None for g in CLASS_FDS}
                continue
            pc[a][c] = {**fd_entry("fd_pca16", P[a][s_sel][:, :n_pca_class], PR[r_sel][:, :n_pca_class], draws, seed),
                        **fd_entry("fd_pca", P[a][s_sel], PR[r_sel], draws, seed),
                        "fd_full": r6(frechet(sim[a][s_sel], real[r_sel]))}
        for g in CLASS_FDS:
            v = [pc[a][c][g] for c in CLASSES]
            pc[a]["mean_" + g] = r6(np.mean(v)) if all(x is not None for x in v) else None
        print(f"  per class {a}: " + ", ".join(f"{c} {pc[a][c]['fd_pca16']}" for c in CLASSES), flush=True)

    def col(key, c=None):
        return [nan_if_none(pc[a][c][key] if c else pc[a][key]) for a in arms]
    sb = {f"{g}_{c}": {f: spearman(col(g, c), [acc[f][a] for a in arms]) for f in FAMILIES}
          for g in CLASS_FDS for c in CLASSES}
    sb.update({f"mean_{g}": {f: spearman(col("mean_" + g), [acc[f][a] for a in arms]) for f in FAMILIES}
               for g in CLASS_FDS})
    sr = {f"{g}_{c}": {f: spearman(col(g, c), [rec[f][a].get(c, np.nan) for a in arms]) for f in FAMILIES}
          for g in ("fd_pca16", "fd_pca") for c in CLASSES}
    flags = [pc[a][c][g + "_ci_contains_point"] for a in arms for c in CLASSES for g in ("fd_pca16", "fd_pca")]
    flags += [out["real_sets"][s]["arms"][a]["fd_pca_ci_contains_point"] for s in out["real_sets"] for a in arms]
    out["per_class"] = {"n_real": n_real, "n_sim": n_sim, "main": "fd_pca16", "arms": pc,
                        "spearman_balanced_accuracy": sb, "spearman_class_recall": sr}
    out["all_ci_contain_point"] = all(f is not False for f in flags)
    return out


def space_files(model: str) -> list:
    return [feat_path("simval", a, model) for a in ARMS] + [feat_path("real", None, model)]


def load_space(model: str, cols) -> tuple[dict, list, np.ndarray, list] | None:
    """Checked features of all ten arms and of the real set for one model, or None when a file is missing."""
    if not all(os.path.exists(f) for f in space_files(model)):
        return None
    sim, ref_keys = {}, None
    for a in ARMS:
        keys, X, meta = load_feats(feat_path("simval", a, model))
        if keys != rows_of("simval", a)[0] or meta.get("limit"):
            raise SystemExit(f"{a}: the feature rows are not the rows.json rows (or a limited run)")
        if meta.get("model", model) != model:
            raise SystemExit(f"{a}: feature file of model {meta.get('model')}, expected {model}")
        if ref_keys is None:
            ref_keys = keys
        elif keys != ref_keys:
            raise SystemExit(f"{a}: sim rows are not aligned with {ARMS[0]}")
        sim[a] = X if cols is None else X[:, cols[0]:cols[1]]
    keys, R, meta = load_feats(feat_path("real", None, model))
    if keys != rows_of("real")[0] or meta.get("limit"):
        raise SystemExit("real: the feature rows are not the rows.json rows (or a limited run)")
    if meta.get("model", model) != model:
        raise SystemExit(f"real: feature file of model {meta.get('model')}, expected {model}")
    labels = [sim_labels(a) for a in ARMS]
    if any(lab != labels[0] for lab in labels):
        raise SystemExit("sim labels differ across arms")
    for X in list(sim.values()) + [R]:
        if not np.isfinite(X).all():
            raise SystemExit("non-finite features")
    return sim, labels[0], (R if cols is None else R[:, cols[0]:cols[1]]), real_labels(keys)


def protocol_deviation(present: bool) -> dict:
    return {"protocol_text": PROTOCOL_TEXT,
            "conflict": "arm5.embed('dino') is p2_head.embed: DINOv2 ViT-B/14, CLS + mean patch token (1,536-d), "
                        "not ViT-S/14 CLS (384-d)",
            "ruling": "R1: both are run and both are primary, each with its own Holm family of nine; vitb14 (main) "
                      "is the space the DINO heads were trained and scored on, vits14_cls is the protocol's literal "
                      "wording; a joint Holm over both spaces' eighteen tests is the strictest reading",
            "main_space": MAIN_SPACE, "protocol_space": PROTOCOL_SPACE, "protocol_space_present": present}


def cmd_gap(out_path: str = GAP_OUT, do_log: bool = True, threads: int = THREADS,
            allow_missing_vits14: bool = False, **kw) -> dict:
    from threadpoolctl import threadpool_limits
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists")
    for space, model, _, role in SPACES:
        gone = [os.path.basename(f) for f in space_files(model) if not os.path.exists(f)]
        if gone and role == "main":
            raise SystemExit(f"main feature files missing in {FEAT_DIR} ({gone[0]} ...): run embed first")
        if gone and role == "protocol" and not allow_missing_vits14:
            raise SystemExit(f"{space} feature files missing in {FEAT_DIR} ({gone[0]} ...): the protocol's literal "
                             f"space is required (R1); run embed --set simval/real --model {model}, or pass "
                             f"--allow-missing-vits14 to run without it (recorded in the file)")
    acc, rec, sc_info = read_scores(SCORES)
    res = {"format": "lockin-simreal-gap/2", "protocol": PROTOCOL, "section": 4, "exploratory": True,
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "script_sha256": sha256_file(os.path.abspath(__file__)),
           "settings": {"pca_components": kw.get("n_pca", N_PCA),
                        "pca_components_per_class": kw.get("n_pca_class", N_PCA_CLASS),
                        "pca_fit": "pooled ten arms + 600 real crops",
                        "kid": {"kernel": "(x.y/d + 1)^3", "subsets": kw.get("kid_subsets", KID_SUBSETS),
                                "size": kw.get("kid_size", KID_SIZE), "seed": SEED},
                        "auc": "StandardScaler + LogisticRegression(C=1, balanced, max_iter 3000), 5-fold, seed 0",
                        "fd_interval": {"method": FD_INTERVAL, "draws": kw.get("draws", DRAWS), "seed": SEED},
                        "spearman": "average ranks; scipy p; exact two-sided permutation p over 10! orderings",
                        "holm": "planned family of nine per primary space; undefined tests count as p = 1",
                        "expected_sign": SIGN},
           "arms": list(ARMS), "arm_names": NAMES, "accuracy_source": {**sc_info, "sha256": sha256_file(SCORES)},
           "balanced_accuracy": acc, "recall": rec, "inputs_sha256": {}, "spaces": {}, "spaces_missing": [],
           "allow_missing_vits14": bool(allow_missing_vits14), "threads": threads}
    t0 = time.time()
    with threadpool_limits(threads):
        for space, model, cols, role in SPACES:
            got = load_space(model, cols)
            if got is None:
                res["spaces_missing"].append(space)
                continue
            sim, slab, R, rlab = got
            for a in ARMS:
                f = feat_path("simval", a, model)
                res["inputs_sha256"][os.path.basename(f)] = sha256_file(f)
            f = feat_path("real", None, model)
            res["inputs_sha256"][os.path.basename(f)] = sha256_file(f)
            print(f"space {space}: d = {R.shape[1]}", flush=True)
            res["spaces"][space] = {"role": role, "main": role == "main", "model": model, "columns": cols,
                                    **analyse(sim, slab, R, rlab, acc, rec, **kw)}
            print(f"space {space} done after {time.time() - t0:.0f} s", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    present = PROTOCOL_SPACE in res["spaces"]
    res["protocol_deviation"] = protocol_deviation(present)
    res["primary"] = primary_block(res, MAIN_SPACE)
    if present:
        res["primary_protocol_space"] = primary_block(res, PROTOCOL_SPACE)
        res["holm_both_spaces"] = holm_block({f"{b['space']}:{k}": p for b in (res["primary"],
                                              res["primary_protocol_space"]) for k, p in b["p_unadjusted"].items()})
    else:
        res["primary_protocol_space"] = {"space": PROTOCOL_SPACE, "missing": True,
                                         "note": "run without the ViT-S/14 files (--allow-missing-vits14)"}
        res["holm_both_spaces"] = None
    res["all_ci_contain_point"] = all(s["all_ci_contain_point"] for s in res["spaces"].values())
    write_new(out_path, (json.dumps(res, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"gap: {len(res['spaces'])} feature space(s), missing {res['spaces_missing']} -> {out_path}", flush=True)
    if do_log:
        log(f"lockin_simreal gap: sim-real gap of the ten arms ({', '.join(res['spaces'])}) -> "
            f"work/out/samedata/lockin/simreal_gap.json")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("embed", "verify", "gap"))
    ap.add_argument("--set", choices=("simval", "real"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", choices=tuple(MODELS), default="vitb14")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--file")
    ap.add_argument("--threads", type=int, default=THREADS, help="BLAS and torch CPU threads (R10)")
    ap.add_argument("--allow-missing-vits14", action="store_true",
                    help="gap only: run without the protocol's literal ViT-S/14 space (R1), recorded in the file")
    a = ap.parse_args(argv)
    from threadpoolctl import threadpool_limits
    threadpool_limits(max(1, a.threads))
    if a.cmd == "embed":
        if not a.set:
            ap.error("embed needs --set")
        cmd_embed(a.set, a.arm, a.device, a.limit, a.model, a.batch, a.threads)
    elif a.cmd == "verify":
        if not a.file:
            ap.error("verify needs --file")
        cmd_verify(a.file)
    else:
        cmd_gap(threads=max(1, a.threads), allow_missing_vits14=a.allow_missing_vits14)
    return 0


if __name__ == "__main__":
    sys.exit(main())
