"""train_head.py -- CMP 728: the MLP head on frozen DINOv2 features, and all predictions (protocol D8, rule 5).

NEW file, written 2026-11-28; review fixes the same day (freeze guards on checkpoints, sim_summary.json and the real
index, the summary rebuilt after every train, CUDA_VISIBLE_DEVICES=-1, input cross-checks).
Contract: scripts/cmp728/CONTRACTS.md (v2), 'Features and models' and 'Predictions'.

Data
  Features: work/out/cmp728/features/sim_<arm>.npz (features.py, with its 'meta'). Splits and labels:
  work/out/cmp728/sim/<arm>/manifest.csv (sample_id, split, label, sha256). Every manifest row must have a feature
  row with the same id and the same non-empty image sha256 (else an error); a sample_id that appears twice in the
  manifest is an error (it could sit in train and val at once); feature rows without a manifest row are ignored.
  Labels are class names mapped to the contract's fixed order: 0 starter_bars, 1 formwork, 2 concrete. Training uses
  split == 'train' only, model selection split == 'val' only (the arm's own held-out poses). Features are used as
  they are (no standardisation: DINOv2's x_norm outputs are already layer-normalised); there is no augmentation (D8).

Input cross-checks (review fix)
  Splits: D7 holds out 10 % of the poses for validation, the same for every arm, and the arms are pose-matched, so
    every arm's manifest must give the same sample_id -> split map (same ids, same splits). When sim/poses.csv
    exists, each manifest's map must also agree with it (every manifest id present there with the same split).
    train() checks its arm against poses.csv; train-all and predict-all also compare the arms with each other.
    A mismatch is an error: a per-arm split bug would otherwise put one arm's training poses into another arm's
    validation cells of the cross-arm matrix.
  Extractor: the 'extractor' of a feature file is taken from its features.py meta: checkpoint sha256, the hub code
    sha256s, preprocessing, precision, feature definition and dimension (not the device: CPU and CUDA fp32 features
    agree to ~4e-6). Every model records the extractor of the features it was trained on. All sim arms must share one
    extractor; predicting a real set or a sim test arm whose extractor differs from the model's is an error (so a
    real set extracted with bf16 or other preprocessing is never scored by fp32 heads). A feature file without
    features.py meta is an error, and a meta 'set' name that is not the expected one (sim_<arm>, real_<variant>) too.
  Models: each .pt must match the sha256 in its .json record. In the simulator matrix, a model whose recorded train
    manifest or train features sha256 differs from the current files of its arm is an error (retrain it).

Head and training (D8)
  MLP Linear(768, 256) - ReLU - Dropout(0.1) - Linear(256, 3), torch default initialisation. Class-balanced cross
  entropy with weights w_c = N_train / (3 * n_c) (sklearn's 'balanced'; a class absent from train is an error), torch's
  weighted mean (divides by the sum of the batch's weights). AdamW lr 1e-3, weight decay 1e-4, betas and eps torch
  defaults; batch 128 (the last, smaller batch of an epoch is kept); 20 epochs; no scheduler.
  After each epoch: macro-F1 over the 3 classes (labels 0, 1, 2, zero_division 0; equals sklearn's
  f1_score(average='macro', labels=[0, 1, 2])) on the val split, argmax predictions in eval mode. The kept checkpoint
  is the epoch with the highest val macro-F1; ties keep the earliest epoch (strict '>').
Determinism: CPU only, torch.set_num_threads(1) (a fixed thread count makes the float reductions run in a fixed
  order on any machine), torch.use_deterministic_algorithms(True), random.seed / np.random.seed / torch.manual_seed
  (seed) before the model is built (initialisation and dropout use torch's global generator), and a separate
  torch.Generator seeded with the seed for the epoch shuffles (torch.randperm). Two runs with one seed give
  bit-identical weights and .pt bytes (test_model.py checks it).
  The CLI is CPU-only and sets CUDA_VISIBLE_DEVICES=-1 in main() before any CUDA call (protocol rule 7). It is not set
  at import, because features.py may need CUDA in a process that imports this module.

Outputs (atomic: <path>.tmp then os.replace; sim_summary.json uses <path>.<pid>.tmp, because parallel per-arm
  trainings may rebuild it at the same time)
  work/out/cmp728/models/<arm>_seed<k>.pt   {format, arch, classes, arm, seed, best_epoch, val_macro_f1, state_dict}
                                            (loadable with torch.load(weights_only=True))
  work/out/cmp728/models/<arm>_seed<k>.json curve per epoch (train loss, val macro-F1, val accuracy, per-class F1),
                                            best epoch, val macro-F1, class counts, class weights, hyper-parameters,
                                            sha256 of this script, of the feature file (with its meta and extractor),
                                            of the manifest and of the .pt
  work/out/cmp728/models/sim_summary.json   {"items": [{"arm", "seed", "macro_f1", "best_epoch", "model_sha256"}]},
                                            the format that score.py --sim-summary reads. Rebuilt from every existing
                                            models/<arm>_seed<k>.json (each checked against its .pt) at the end of
                                            every train() and at the start of predict-all; the file is left untouched
                                            when its content would not change. With parallel trainings, the last
                                            rebuild (or predict-all's) is the complete one.
  Predictions (columns crop_id, model, seed, pred, p_starter_bars, p_formwork, p_concrete; model = the arm name;
  pred = the class name of the argmax, the lowest index on a tie; probabilities = softmax, '%.9g'):
  work/out/cmp728/preds/<variant>/<arm>_seed<k>.csv           real crops of features/real_<variant>.npz, rows in the
                                                              order of real/crops_manifest.csv for that variant
                                                              (crop_id from the manifest; sha256 must match).
  work/out/cmp728/preds/<variant>/index.json                  sha256 of each CSV, of its model and inputs, and the
                                                              features.py meta of the real set and of every model's
                                                              training set (rule 5: predictions are hashed before any
                                                              scoring); 'first_written' and 'history' record when the
                                                              hashes first existed.
  work/out/cmp728/preds_sim/<arm>_seed<k>__on_<test_arm>.csv  every arm's val split (crop_id = sample_id).
  work/out/cmp728/preds_sim/matrix.json                       macro-F1 of each (train arm, seed, test arm) cell,
                                                              plus per-train-arm seed means, with the hashes.
  --allow-missing predicts with the models that exist and skips simulator test arms whose features or manifest do
  not exist; without it, anything missing is an error.

Freeze guards (protocol rule 5: no checkpoint is changed after real-frame predictions exist; earlier outputs are kept)
  A model is frozen when some preds/<variant>/index.json lists it. Moving a file aside means renaming it to
  <name>.replaced.<YYYYmmddTHHMMSS>[.n] in its folder (the vlm_baseline.py convention; score.py ignores such names).
  - Real-prediction CSV: identical bytes are left untouched; other bytes are an error unless --overwrite, which moves
    the old CSV aside first.
  - Checkpoint: train() of a frozen model whose new .pt bytes equal the frozen sha256 leaves the .pt and .json
    untouched; other bytes are an error unless --overwrite, which moves the old .pt and .json aside first.
  - sim_summary.json: once any real index exists, a change of the macro_f1 or model_sha256 of an existing item, or a
    removed item, is an error unless --overwrite; before any change a copy of the old file is kept aside under the
    .replaced name (a new item for a model that is not frozen is allowed). Without a real index it is just rewritten.
  - index.json: left untouched when its variant, n_crops, files_sha256, models, features, train_features and
    manifest are all unchanged (so 'written' keeps the first time); otherwise a copy of the old index is kept aside
    under the .replaced name, then the index is replaced atomically, carrying 'first_written' and 'history' forward.
  Simulator predictions are always rewritten.

CLI
  python -B scripts/cmp728/train_head.py train --arm A --seed K [--overwrite]
  python -B scripts/cmp728/train_head.py train-all [--overwrite]
  python -B scripts/cmp728/train_head.py predict-all [--sim-only | --real-only] [--overwrite] [--allow-missing]

Public API
  MLPHead(in_dim=768, hidden=256, n_classes=3, dropout=0.1)
  macro_f1(y_true, y_pred, n_classes=3) -> (float, list per-class F1)
  class_weights(y, n_classes=3) -> np.ndarray
  extractor_of(meta, where) -> dict
  load_arm(arm, features_dir=..., sim_dir=...) -> dict(ids, X, y, split, feat_path, feat_sha256, feat_meta,
                                                       extractor, manifest_path, manifest_sha256, ...)
  check_splits(datas: {arm: load_arm dict}, sim_dir) -> dict
  fit(X_tr, y_tr, X_va, y_va, seed, *, epochs=20, batch_size=128, lr=1e-3, weight_decay=1e-4) -> dict
  train(arm, seed, *, out_root=OUT, data=None, overwrite=False, summary=True) -> dict (the .json record)
  train_all(*, out_root=OUT, arms=ARMS, seeds=SEEDS, overwrite=False) -> dict (the summary)
  write_sim_summary(out_root=OUT, *, overwrite=False) -> dict or None
  frozen_models(out_root=OUT) -> {model name: [(index path, sha256)]}
  load_head(path) -> (MLPHead, blob)
  predict_proba(model, X) -> np.ndarray (N, 3)
  write_predictions(path, ids, model_name, seed, probs, *, frozen=False, overwrite=False) -> sha256 of the CSV
  predict_all(*, out_root=OUT, arms=ARMS, seeds=SEEDS, sim=True, real=True, overwrite=False,
              allow_missing=False) -> dict
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # the PhD scripts' fix for the anaconda libiomp5 clash

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "work", "out", "cmp728")
CLASSES = ("starter_bars", "formwork", "concrete")
ARMS = ("plain", "appearance", "clutter")
SEEDS = (0, 1, 2)
VARIANTS = ("noise", "zero")
PRED_COLUMNS = ("crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete")
HP = {"in_dim": 768, "hidden": 256, "n_classes": 3, "dropout": 0.1, "optimizer": "AdamW", "lr": 1e-3,
      "weight_decay": 1e-4, "batch_size": 128, "epochs": 20, "loss": "class-balanced cross entropy",
      "selection": "best val macro-F1, earliest on ties", "threads": 1, "device": "cpu"}
TRAIN_THREADS = 1
INDEX_KEYS = ("variant", "n_crops", "files_sha256", "models", "features", "train_features", "manifest")


# ------------------------------------------------------------------------------------------------ helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _atomic_bytes(path: str, data: bytes, tmp: str | None = None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = tmp or path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, indent=1, ensure_ascii=False).encode("utf-8")


def _atomic_json(path: str, obj, tmp: str | None = None) -> None:
    _atomic_bytes(path, _json_bytes(obj), tmp)


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _plain(obj):
    """obj as it reads back from JSON (tuples -> lists), for comparisons with loaded JSON."""
    return json.loads(json.dumps(obj))


def _rel(path: str) -> str:
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:
        return p.replace("\\", "/")
    return p.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _side_path(path: str, tag: str = "replaced") -> str:
    """<path>.<tag>.<YYYYmmddTHHMMSS>[.n], not yet existing (the vlm_baseline.py convention)."""
    side = f"{path}.{tag}.{time.strftime('%Y%m%dT%H%M%S')}"
    base, n = side, 1
    while os.path.exists(side):
        side = f"{base}.{n}"
        n += 1
    return side


def _move_aside(path: str) -> str:
    side = _side_path(path)
    os.replace(path, side)
    return side


def script_sha256() -> str:
    return sha256_file(os.path.abspath(__file__))


def _read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _load_npz(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict | None]:
    """(ids, feats, sha256, meta or None) of a features.py set."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"])) if "meta" in z.files else None
        return z["ids"].astype(str), z["feats"].astype(np.float32), z["sha256"].astype(str), meta


def extractor_of(meta: dict | None, where: str) -> dict:
    """The extractor settings of a features.py meta (see 'Input cross-checks'); an error when they are absent."""
    if not meta:
        raise ValueError(f"{where}: no features.py meta, so the extractor settings cannot be checked")
    try:
        h = meta["sha256"]
        return _plain({"checkpoint_sha256": h["checkpoint"],
                       "hub_sha256": {k: h[k] for k in sorted(h) if k.startswith("hub:")},
                       "preprocess": meta["preprocess"], "precision": meta["precision"],
                       "feature": meta["feature"], "dim": int(meta["dim"])})
    except (KeyError, TypeError) as e:
        raise ValueError(f"{where}: features.py meta lacks {e}") from None


def _same_extractor(a: dict, b: dict, what: str) -> None:
    if a != b:
        keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise ValueError(f"{what}: extractor settings differ in {keys}: {[a.get(k) for k in keys]} vs "
                         f"{[b.get(k) for k in keys]}")


# ------------------------------------------------------------------------------------------------ model
class MLPHead(nn.Module):
    """768-256-3 MLP: Linear, ReLU, Dropout(0.1), Linear."""

    def __init__(self, in_dim: int = 768, hidden: int = 256, n_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def macro_f1(y_true, y_pred, n_classes: int = 3) -> tuple[float, list[float]]:
    """Mean over classes 0..n-1 of F1 = 2TP / (2TP + FP + FN); a class with 2TP + FP + FN = 0 scores 0."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per = []
    for c in range(n_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        den = 2 * tp + fp + fn
        per.append(2 * tp / den if den else 0.0)
    return float(np.mean(per)), per


def class_weights(y, n_classes: int = 3) -> np.ndarray:
    """w_c = N / (n_classes * n_c); every class must occur."""
    counts = np.bincount(np.asarray(y), minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"a class is absent from the training split: counts {counts.tolist()}")
    return (len(y) / (n_classes * counts)).astype(np.float32)


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(TRAIN_THREADS)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch: int = 4096) -> np.ndarray:
    """Softmax probabilities (N, 3) float32 in eval mode, on CPU."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.softmax(model(torch.from_numpy(np.ascontiguousarray(X[i:i + batch]))), dim=1).numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 3), np.float32)


def fit(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, seed: int, *, epochs: int = 20,
        batch_size: int = 128, lr: float = 1e-3, weight_decay: float = 1e-4, log=print) -> dict:
    """Train one head; return {'state_dict' (best epoch), 'best_epoch' (1-based), 'val_macro_f1', 'curve',
    'class_weights'}. Deterministic given the seed (see the module docstring)."""
    set_determinism(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    w = class_weights(y_tr)
    model = MLPHead(Xt.shape[1], HP["hidden"], HP["n_classes"], HP["dropout"])
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(w))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    best = {"f1": -1.0, "epoch": None, "state": None}
    curve = []
    n = len(Xt)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        loss_sum, seen = 0.0, 0
        for b in range(0, n, batch_size):
            idx = perm[b:b + batch_size]
            loss = crit(model(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(idx)
            seen += len(idx)
        pred = predict_proba(model, X_va).argmax(1)
        f1, per = macro_f1(y_va, pred)
        acc = float(np.mean(pred == np.asarray(y_va))) if len(y_va) else 0.0
        curve.append({"epoch": epoch, "train_loss": loss_sum / seen, "val_macro_f1": f1, "val_acc": acc,
                      "val_f1_per_class": dict(zip(CLASSES, per))})
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": epoch, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        log(f"  epoch {epoch:2d} loss {loss_sum / seen:.4f} val macro-F1 {f1:.4f} acc {acc:.4f}")
    return {"state_dict": best["state"], "best_epoch": best["epoch"], "val_macro_f1": best["f1"], "curve": curve,
            "class_weights": w.tolist()}


# ------------------------------------------------------------------------------------------------ data
def load_arm(arm: str, features_dir: str | None = None, sim_dir: str | None = None) -> dict:
    """Join features/sim_<arm>.npz with sim/<arm>/manifest.csv by id; check ids, sha256, labels, splits and the
    feature meta; map labels to indices."""
    features_dir = features_dir or os.path.join(OUT, "features")
    sim_dir = sim_dir or os.path.join(OUT, "sim")
    feat_path = os.path.join(features_dir, f"sim_{arm}.npz")
    man_path = os.path.join(sim_dir, arm, "manifest.csv")
    ids, feats, shas, meta = _load_npz(feat_path)
    extractor = extractor_of(meta, feat_path)
    if meta.get("set") not in (None, f"sim_{arm}"):
        raise ValueError(f"{feat_path}: meta says set {meta.get('set')!r}, expected 'sim_{arm}'")
    pos = {s: i for i, s in enumerate(ids)}
    rows = _read_csv(man_path)
    if not rows:
        raise ValueError(f"{man_path}: empty")
    if "sha256" not in rows[0]:
        raise ValueError(f"{man_path}: no sha256 column (contract)")
    sel, y, split, out_ids, seen = [], [], [], [], set()
    for r in rows:
        sid = r["sample_id"]
        if sid in seen:
            raise ValueError(f"{man_path}: sample_id {sid!r} appears twice")
        seen.add(sid)
        if sid not in pos:
            raise ValueError(f"{feat_path}: no feature for manifest sample {sid!r}")
        i = pos[sid]
        if not r["sha256"]:
            raise ValueError(f"{man_path}: {sid}: empty sha256")
        if r["sha256"].lower() != shas[i]:
            raise ValueError(f"{sid}: manifest sha256 differs from the feature file's (stale features?)")
        if r["label"] not in CLASSES:
            raise ValueError(f"{sid}: label {r['label']!r} is not a class")
        if r["split"] not in ("train", "val"):
            raise ValueError(f"{sid}: split {r['split']!r} is not train|val")
        sel.append(i)
        y.append(CLASSES.index(r["label"]))
        split.append(r["split"])
        out_ids.append(sid)
    return {"arm": arm, "ids": np.array(out_ids), "X": feats[np.array(sel)], "y": np.array(y, dtype=np.int64),
            "split": np.array(split), "feat_path": feat_path, "feat_sha256": sha256_file(feat_path),
            "feat_meta": meta, "extractor": extractor, "manifest_path": man_path,
            "manifest_sha256": sha256_file(man_path)}


def check_splits(datas: dict, sim_dir: str | None = None) -> dict:
    """Every arm's sample_id -> split map must equal poses.csv's (when it exists) and the other arms'; all arms
    must share one extractor. Returns a record of what was checked."""
    sim_dir = sim_dir or os.path.join(OUT, "sim")
    maps = {arm: dict(zip(d["ids"].tolist(), d["split"].tolist())) for arm, d in datas.items()}
    rec = {"arms": list(maps), "poses_csv": None, "poses_sha256": None}
    poses = os.path.join(sim_dir, "poses.csv")
    if os.path.exists(poses):
        ref = {}
        for r in _read_csv(poses):
            if r["sample_id"] in ref:
                raise ValueError(f"{poses}: sample_id {r['sample_id']!r} appears twice")
            ref[r["sample_id"]] = r["split"]
        for arm, m in maps.items():
            bad = [s for s, sp in m.items() if ref.get(s) != sp]
            if bad:
                raise ValueError(f"{arm}: {len(bad)} manifest samples are missing from {poses} or have another "
                                 f"split there, e.g. {bad[:3]}")
        rec.update(poses_csv=_rel(poses), poses_sha256=sha256_file(poses))
    arms = list(maps)
    for a in arms[1:]:
        m0, m1 = maps[arms[0]], maps[a]
        if m1 != m0:
            only = sorted(set(m0) ^ set(m1))
            diff = sorted(s for s in set(m0) & set(m1) if m0[s] != m1[s])
            raise ValueError(f"arms {arms[0]} and {a}: sample_id -> split maps differ (D7: the same held-out poses "
                             f"for every arm): {len(only)} ids in one arm only (e.g. {only[:3]}), {len(diff)} ids "
                             f"with another split (e.g. {diff[:3]})")
        _same_extractor(datas[arms[0]]["extractor"], datas[a]["extractor"],
                        f"sim_{arms[0]} vs sim_{a}")
    rec["n_val"] = int(sum(1 for v in maps[arms[0]].values() if v == "val")) if arms else 0
    return rec


def _counts(y) -> dict:
    c = np.bincount(np.asarray(y, dtype=np.int64), minlength=3)
    return dict(zip(CLASSES, (int(v) for v in c)))


# ------------------------------------------------------------------------------------------------ freeze registry
def frozen_models(out_root: str = OUT) -> dict[str, list[tuple[str, str]]]:
    """{'<arm>_seed<k>': [(index.json path, model sha256), ...]} from every preds/<variant>/index.json."""
    out: dict[str, list[tuple[str, str]]] = {}
    preds = os.path.join(out_root, "preds")
    if not os.path.isdir(preds):
        return out
    for variant in sorted(os.listdir(preds)):
        ix = os.path.join(preds, variant, "index.json")
        if os.path.isfile(ix):
            for name, info in _read_json(ix).get("models", {}).items():
                out.setdefault(name, []).append((ix, info["sha256"]))
    return out


def _any_real_index(out_root: str) -> bool:
    preds = os.path.join(out_root, "preds")
    return os.path.isdir(preds) and any(os.path.isfile(os.path.join(preds, v, "index.json"))
                                        for v in os.listdir(preds))


# ------------------------------------------------------------------------------------------------ train
def model_paths(out_root: str, arm: str, seed: int) -> tuple[str, str]:
    base = os.path.join(out_root, "models", f"{arm}_seed{seed}")
    return base + ".pt", base + ".json"


def train(arm: str, seed: int, *, out_root: str = OUT, data: dict | None = None, overwrite: bool = False,
          summary: bool = True, log=print) -> dict:
    """Train <arm> with <seed> on its train split, select on its val split, write the .pt and .json (freeze guard
    in the module docstring), then rebuild models/sim_summary.json (unless summary=False)."""
    t0 = time.time()
    data = data or load_arm(arm, os.path.join(out_root, "features"), os.path.join(out_root, "sim"))
    split_check = check_splits({arm: data}, os.path.join(out_root, "sim"))
    tr, va = data["split"] == "train", data["split"] == "val"
    if not tr.any() or not va.any():
        raise ValueError(f"{arm}: needs both train and val rows (train {int(tr.sum())}, val {int(va.sum())})")
    log(f"[train] {arm} seed {seed}: train {int(tr.sum())}, val {int(va.sum())}")
    res = fit(data["X"][tr], data["y"][tr], data["X"][va], data["y"][va], seed, epochs=HP["epochs"],
              batch_size=HP["batch_size"], lr=HP["lr"], weight_decay=HP["weight_decay"], log=log)
    pt_path, js_path = model_paths(out_root, arm, seed)
    name = f"{arm}_seed{seed}"
    blob = {"format": "cmp728_head_v1", "arch": {k: HP[k] for k in ("in_dim", "hidden", "n_classes", "dropout")},
            "classes": list(CLASSES), "arm": arm, "seed": int(seed), "best_epoch": int(res["best_epoch"]),
            "val_macro_f1": float(res["val_macro_f1"]), "state_dict": res["state_dict"]}
    buf = io.BytesIO()
    torch.save(blob, buf)
    pt_bytes = buf.getvalue()
    new_sha = hashlib.sha256(pt_bytes).hexdigest()
    # freeze guard (rule 5)
    frozen = frozen_models(out_root).get(name, [])
    conflict = [ix for ix, s in frozen if s != new_sha]
    if frozen and not conflict and os.path.exists(pt_path) and sha256_file(pt_path) == new_sha \
            and os.path.exists(js_path):
        log(f"[train] {name}: identical to the frozen checkpoint; .pt and .json left untouched")
        if summary:
            write_sim_summary(out_root, overwrite=overwrite, log=log)
        return _read_json(js_path)
    moved = []
    if conflict:
        if not overwrite:
            raise RuntimeError(f"{name}: the new checkpoint (sha256 {new_sha[:12]}) differs from the one frozen by "
                               f"{[_rel(c) for c in conflict]} (protocol rule 5); use --overwrite only with an "
                               f"appended deviation")
        for p in (pt_path, js_path):
            if os.path.exists(p):
                moved.append(_rel(_move_aside(p)))
        log(f"[train] {name}: frozen checkpoint replaced (--overwrite); old files kept as {moved}")
    _atomic_bytes(pt_path, pt_bytes)
    rec = {"arm": arm, "seed": int(seed), "best_epoch": int(res["best_epoch"]),
           "val_macro_f1": float(res["val_macro_f1"]), "curve": res["curve"],
           "class_counts": {"train": _counts(data["y"][tr]), "val": _counts(data["y"][va])},
           "class_weights": dict(zip(CLASSES, res["class_weights"])), "hyperparameters": HP,
           "features": {"path": _rel(data["feat_path"]), "sha256": data["feat_sha256"],
                        "extractor": data["extractor"], "meta": data["feat_meta"]},
           "manifest": {"path": _rel(data["manifest_path"]), "sha256": data["manifest_sha256"]},
           "split_check": split_check,
           "model": {"path": _rel(pt_path), "sha256": sha256_file(pt_path)},
           "script_sha256": script_sha256(),
           "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]},
           "train_seconds": round(time.time() - t0, 2)}
    if moved:
        rec["replaced"] = {"files": moved, "time": _now()}
    _atomic_json(js_path, rec)
    log(f"[train] {arm} seed {seed}: best epoch {rec['best_epoch']} val macro-F1 {rec['val_macro_f1']:.4f} "
        f"-> {_rel(pt_path)}")
    if summary:
        write_sim_summary(out_root, overwrite=overwrite, log=log)
    return rec


def write_sim_summary(out_root: str = OUT, *, overwrite: bool = False, log=print) -> dict | None:
    """Rebuild models/sim_summary.json from every existing models/<arm>_seed<k>.json (arms ARMS, seeds SEEDS),
    each checked against its .pt. Freeze guard in the module docstring. Returns the summary (None: no model)."""
    items = []
    for arm in ARMS:
        for seed in SEEDS:
            pt, js = model_paths(out_root, arm, seed)
            if not os.path.exists(js):
                if os.path.exists(pt):
                    raise ValueError(f"{pt} has no .json record")
                continue
            rec = _read_json(js)
            if not os.path.exists(pt):
                raise ValueError(f"{js}: its checkpoint {pt} is missing")
            sha = sha256_file(pt)
            if sha != rec["model"]["sha256"]:
                raise ValueError(f"{pt}: sha256 {sha[:12]} differs from its record {rec['model']['sha256'][:12]} "
                                 f"in {js}")
            items.append({"arm": arm, "seed": int(seed), "macro_f1": rec["val_macro_f1"],
                          "best_epoch": rec["best_epoch"], "model_sha256": sha})
    if not items:
        return None
    doc = {"items": items, "script_sha256": script_sha256(),
           "note": "held-out simulator val macro-F1 per arm and seed (score.py --sim-summary format); rebuilt from "
                   "models/<arm>_seed<k>.json"}
    path = os.path.join(out_root, "models", "sim_summary.json")
    old = _read_json(path) if os.path.exists(path) else None
    strip = lambda d: {k: v for k, v in d.items() if k != "history"}  # noqa: E731
    if old is not None and strip(old) == _plain(doc):
        return old
    if old is not None:
        if _any_real_index(out_root):
            key = lambda d: {(i["arm"], i["seed"]): (i.get("macro_f1"), i.get("model_sha256"))  # noqa: E731
                             for i in d.get("items", [])}
            ko, kn = key(old), key(doc)
            changed = sorted(k for k in ko if kn.get(k) != ko[k])
            if changed and not overwrite:
                raise RuntimeError(f"{path}: items {changed} would change after real predictions exist (protocol "
                                   f"rule 5); use --overwrite only with an appended deviation")
            # the old file is copied aside first and then replaced atomically, so a summary always exists
            doc["history"] = old.get("history", []) + [{"replaced_time": _now(), "changed": [list(k) for k in
                                                                                             changed]}]
            side = _side_path(path)
            _atomic_bytes(side, _json_bytes(old), side + ".tmp")
            doc["history"][-1]["kept_as"] = os.path.basename(side)
            log(f"[summary] old {_rel(path)} kept as {os.path.basename(side)}")
        elif "history" in old:
            doc["history"] = old["history"]
    _atomic_json(path, doc, f"{path}.{os.getpid()}.tmp")
    return doc


def train_all(*, out_root: str = OUT, arms=ARMS, seeds=SEEDS, overwrite: bool = False, log=print) -> dict:
    """Load and cross-check every arm, train every (arm, seed), then rebuild sim_summary.json once."""
    datas = {arm: load_arm(arm, os.path.join(out_root, "features"), os.path.join(out_root, "sim")) for arm in arms}
    check_splits(datas, os.path.join(out_root, "sim"))
    for arm in arms:
        for seed in seeds:
            train(arm, seed, out_root=out_root, data=datas[arm], overwrite=overwrite, summary=False, log=log)
    return write_sim_summary(out_root, overwrite=overwrite, log=log)


# ------------------------------------------------------------------------------------------------ predict
def load_head(path: str) -> tuple[MLPHead, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("format") != "cmp728_head_v1" or tuple(blob["classes"]) != CLASSES:
        raise ValueError(f"{path}: not a cmp728 head with the contract's classes")
    a = blob["arch"]
    model = MLPHead(a["in_dim"], a["hidden"], a["n_classes"], a["dropout"])
    model.load_state_dict(blob["state_dict"], strict=True)
    return model.eval(), blob


def predictions_csv(ids, model_name: str, seed: int, probs: np.ndarray) -> bytes:
    """The contract's prediction CSV as bytes (LF line ends, '%.9g' probabilities, argmax class name)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(PRED_COLUMNS)
    for cid, p in zip(ids, probs):
        w.writerow([cid, model_name, int(seed), CLASSES[int(np.argmax(p))]] + [format(float(v), ".9g") for v in p])
    return buf.getvalue().encode("utf-8")


def write_predictions(path: str, ids, model_name: str, seed: int, probs: np.ndarray, *, frozen: bool = False,
                      overwrite: bool = False, log=print) -> str:
    """Write one prediction CSV atomically; return its sha256. frozen=True applies the rule-5 guard: identical
    bytes are left untouched, other bytes are an error unless overwrite (the old CSV is then moved aside)."""
    data = predictions_csv(ids, model_name, seed, probs)
    sha = hashlib.sha256(data).hexdigest()
    if frozen and os.path.exists(path):
        with open(path, "rb") as f:
            old = f.read()
        if old == data:
            return sha
        if not overwrite:
            raise RuntimeError(f"{path} exists with other predictions; frozen by protocol rule 5 "
                               f"(use --overwrite only with an appended deviation)")
        log(f"[predict] {_rel(path)} replaced (--overwrite); old kept as {os.path.basename(_move_aside(path))}")
    _atomic_bytes(path, data)
    return sha


def _real_inputs(out_root: str, variant: str) -> tuple[list[str], np.ndarray, str, str, dict]:
    """(crop_ids in manifest order, features, feature path, manifest path, feature meta) for one real variant."""
    feat_path = os.path.join(out_root, "features", f"real_{variant}.npz")
    man_path = os.path.join(out_root, "real", "crops_manifest.csv")
    ids, feats, shas, meta = _load_npz(feat_path)
    extractor_of(meta, feat_path)
    if meta.get("set") not in (None, f"real_{variant}"):
        raise ValueError(f"{feat_path}: meta says set {meta.get('set')!r}, expected 'real_{variant}'")
    pos = {s: i for i, s in enumerate(ids)}
    rows = [r for r in _read_csv(man_path) if r["variant"] == variant]
    if not rows:
        raise ValueError(f"{man_path}: no rows with variant {variant!r}")
    order, crop_ids = [], []
    for r in rows:
        cid = r["crop_id"]
        if cid not in pos:
            raise ValueError(f"{feat_path}: no feature for crop {cid!r}")
        if not r.get("sha256"):
            raise ValueError(f"{man_path}: {cid}: no sha256")
        if r["sha256"].lower() != shas[pos[cid]]:
            raise ValueError(f"{cid}: manifest sha256 differs from the feature file's (stale features?)")
        order.append(pos[cid])
        crop_ids.append(cid)
    if len(set(crop_ids)) != len(crop_ids):
        raise ValueError(f"{man_path}: duplicate crop_id within variant {variant!r}")
    return crop_ids, feats[np.array(order)], feat_path, man_path, meta


def _write_index(path: str, core: dict, log=print) -> dict:
    """index.json with the freeze rule of the module docstring (untouched when the core is unchanged)."""
    core = _plain(core)
    old = _read_json(path) if os.path.exists(path) else None
    if old is not None and all(old.get(k) == core[k] for k in INDEX_KEYS):
        log(f"[predict] {_rel(path)} unchanged (first written {old.get('first_written', old.get('written'))})")
        return old
    doc = dict(core, script_sha256=script_sha256(), written=_now())
    if old is None:
        doc["first_written"] = doc["written"]
        doc["history"] = []
    else:
        side = _side_path(path)
        _atomic_bytes(side, _json_bytes(old), side + ".tmp")
        doc["first_written"] = old.get("first_written", old.get("written"))
        doc["history"] = old.get("history", []) + [{"kept_as": os.path.basename(side), "written": old.get("written"),
                                                    "changed": [k for k in INDEX_KEYS if old.get(k) != core[k]]}]
        log(f"[predict] old {_rel(path)} kept as {os.path.basename(side)}")
    _atomic_json(path, doc)
    return doc


def predict_all(*, out_root: str = OUT, arms=ARMS, seeds=SEEDS, sim: bool = True, real: bool = True,
                overwrite: bool = False, allow_missing: bool = False, log=print) -> dict:
    """Real-set predictions (frozen by rule 5) and the simulator cross-arm matrix, for every trained model."""
    models = {}
    for arm in arms:
        for seed in seeds:
            pt, js = model_paths(out_root, arm, seed)
            if os.path.exists(pt):
                if not os.path.exists(js):
                    raise FileNotFoundError(f"{pt} has no .json record")
                rec = _read_json(js)
                if sha256_file(pt) != rec["model"]["sha256"]:
                    raise ValueError(f"{pt}: sha256 differs from its record in {js}")
                if "extractor" not in rec.get("features", {}):
                    raise ValueError(f"{js}: no training extractor recorded (retrain with this script)")
                models[(arm, seed)] = (pt, load_head(pt)[0], rec)
            elif not allow_missing:
                raise FileNotFoundError(f"{pt} missing (train first, or pass --allow-missing)")
    if not models:
        raise FileNotFoundError("no trained model")
    write_sim_summary(out_root, overwrite=overwrite, log=log)
    model_info = {f"{a}_seed{s}": {"path": _rel(pt), "sha256": rec["model"]["sha256"]}
                  for (a, s), (pt, _, rec) in models.items()}
    train_features = {f"{a}_seed{s}": {k: rec["features"][k] for k in ("path", "sha256", "meta")}
                      for (a, s), (_, _, rec) in models.items()}
    result = {"script_sha256": script_sha256(), "models": model_info}
    if real:
        for variant in VARIANTS:
            crop_ids, X, feat_path, man_path, meta = _real_inputs(out_root, variant)
            ext = extractor_of(meta, feat_path)
            for (arm, seed), (_, _, rec) in models.items():
                _same_extractor(rec["features"]["extractor"], ext, f"{arm}_seed{seed} (trained on "
                                f"{rec['features']['path']}) vs {_rel(feat_path)}")
            files = {}
            for (arm, seed), (pt, model, _) in models.items():
                path = os.path.join(out_root, "preds", variant, f"{arm}_seed{seed}.csv")
                files[os.path.basename(path)] = write_predictions(path, crop_ids, arm, seed, predict_proba(model, X),
                                                                  frozen=True, overwrite=overwrite, log=log)
            core = {"variant": variant, "n_crops": len(crop_ids), "files_sha256": files, "models": model_info,
                    "features": {"path": _rel(feat_path), "sha256": sha256_file(feat_path), "meta": meta},
                    "train_features": train_features,
                    "manifest": {"path": _rel(man_path), "sha256": sha256_file(man_path)}}
            index = _write_index(os.path.join(out_root, "preds", variant, "index.json"), core, log=log)
            result[f"real_{variant}"] = index
            log(f"[predict] real {variant}: {len(crop_ids)} crops x {len(models)} models")
    if sim:
        datas = {}
        for test_arm in arms:
            try:
                datas[test_arm] = load_arm(test_arm, os.path.join(out_root, "features"),
                                           os.path.join(out_root, "sim"))
            except FileNotFoundError as e:
                if not allow_missing:
                    raise
                log(f"[predict] sim: test arm {test_arm} skipped ({e})")
        split_check = check_splits(datas, os.path.join(out_root, "sim")) if datas else None
        for (arm, seed), (_, _, rec) in models.items():
            if arm in datas and (rec["manifest"]["sha256"] != datas[arm]["manifest_sha256"]
                                 or rec["features"]["sha256"] != datas[arm]["feat_sha256"]):
                raise ValueError(f"{arm}_seed{seed} was trained on another manifest or feature file than the "
                                 f"current {arm} files; retrain it")
            for test_arm, d in datas.items():
                _same_extractor(rec["features"]["extractor"], d["extractor"], f"{arm}_seed{seed} vs sim_{test_arm}")
        cells, inputs = [], {}
        for test_arm, d in datas.items():
            va = d["split"] == "val"
            inputs[test_arm] = {"features": {"path": _rel(d["feat_path"]), "sha256": d["feat_sha256"]},
                                "manifest": {"path": _rel(d["manifest_path"]), "sha256": d["manifest_sha256"]},
                                "n_val": int(va.sum())}
            for (arm, seed), (pt, model, _) in models.items():
                probs = predict_proba(model, d["X"][va])
                path = os.path.join(out_root, "preds_sim", f"{arm}_seed{seed}__on_{test_arm}.csv")
                sha = write_predictions(path, d["ids"][va], arm, seed, probs)
                f1, per = macro_f1(d["y"][va], probs.argmax(1))
                cells.append({"train_arm": arm, "seed": seed, "test_arm": test_arm, "macro_f1": f1,
                              "f1_per_class": dict(zip(CLASSES, per)), "csv": _rel(path), "csv_sha256": sha})
        means = {}
        for arm in arms:
            for test_arm in arms:
                v = [c["macro_f1"] for c in cells if c["train_arm"] == arm and c["test_arm"] == test_arm]
                if v:
                    means[f"{arm}__on_{test_arm}"] = float(np.mean(v))
        matrix = {"cells": cells, "seed_means": means, "inputs": inputs, "models": model_info,
                  "split_check": split_check, "script_sha256": result["script_sha256"]}
        _atomic_json(os.path.join(out_root, "preds_sim", "matrix.json"), matrix)
        result["sim_matrix"] = matrix
        log("[predict] sim matrix (seed means): " + ", ".join(f"{k} {v:.3f}" for k, v in means.items()))
    return result


def main(argv=None) -> int:
    # CPU-only tool: hide the GPU before anything can initialise CUDA (protocol rule 7; torch initialises lazily)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--seed", required=True, type=int)
    ta = sub.add_parser("train-all")
    p = sub.add_parser("predict-all")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--sim-only", action="store_true")
    g.add_argument("--real-only", action="store_true")
    p.add_argument("--allow-missing", action="store_true", help="predict with the models that exist")
    for s in (t, ta, p):
        s.add_argument("--overwrite", action="store_true",
                       help="replace frozen outputs (needs an appended deviation; old files are kept aside)")
        s.add_argument("--out-root", default=OUT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.arm, a.seed, out_root=a.out_root, overwrite=a.overwrite)
    elif a.cmd == "train-all":
        train_all(out_root=a.out_root, overwrite=a.overwrite)
    else:
        predict_all(out_root=a.out_root, sim=not a.real_only, real=not a.sim_only, overwrite=a.overwrite,
                    allow_missing=a.allow_missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
