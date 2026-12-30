"""cmp_train.py -- CMP 728 comparison study, first round (protocol D121): the DINOv2 heads and their predictions.

NEW file, written 2026-12-01. The frozen train_head.py is imported, never edited or copied: Part 1 trains through
train_head.train with its data passed in (as remedies.py and ext_seeds.py do); Part 2 uses its MLPHead,
set_determinism, predict_proba and predictions_csv. Seed 0 only in this round.

Inputs (all under work/out/cmp728/)
  cmp/lists/<name>.csv      the lists of cmp_data.py (columns LIST_COLUMNS)
  features/<name>.npz       features.py sets (ids = sample_id), and real_noise / real_zero (ids = crop_id)
  real/crops_manifest.csv   the course crops (crop_id, variant, floor, column_id, sha256)
  cmp/lists/groups.json     {column_id: group 0-4} (Part 2)
This script opens no label file. The labels it uses are the 'label' column of the lists.

Commands
  part1 --model cmp1_gercekci|cmp1_kat1mixed
    features/<model>.npz and lists/<model>.csv must join one to one by id with equal sha256, and the feature file
    must have been extracted from that list (meta list_sha256). train_head.train(model, 0, out_root=cmp, data=...,
    summary=False) writes cmp/models/<model>_seed0.pt/.json only. Its freeze guard reads <out_root>/preds/*/index.json
    and its split check reads <out_root>/sim/poses.csv; this script refuses to run if cmp/preds or cmp/sim exists, so
    neither can match. Predictions of every course crop of both variants (manifest order) go to
    preds_cmp/<variant>/<model>_seed0.csv, and D30's restricted decision to preds_cmp_restricted/<variant>/...:
    p_starter_bars = 0, p_formwork and p_concrete renormalised to sum to 1, pred = the larger (a tie: formwork).
  part2 --source real|twin|mixed
    Refuses unless freeze/cmp_part1_preds.sha256 exists. lists/cmp2_<source>.csv (labelled, grouped) joins
    features/cmp2_<source>.npz, which was extracted from lists/cmp2_<source>_paths.csv (every list row needs a feature
    row with its id and sha256; the feature file may hold more views). For each group g in 0..4 a 2-output head
    (0 formwork, 1 concrete) is trained on the rows with group != g and one of these two labels: D8's head and
    optimiser (HP2), class-balanced weights over the classes present, 20 epochs, the LAST epoch kept, CPU, one thread,
    seed 0. Models: cmp/models/cmp2_<source>_g<g>_seed0.pt/.json (the .json holds no class count). Every course crop
    is predicted by the model of its column's group (a column without a group: group 0's model), with
    p_starter_bars = 0: preds_cmp/<variant>/cmp2_<source>_seed0.csv.
    Prints only rows per group and floor, and the output paths with their sha256.
  freeze --part 1|2
    Writes freeze/cmp_part<k>_preds.sha256 (lines '<sha256> *<path relative to ROOT>'). Refuses if it exists or if an
    expected prediction file is missing.
A part refuses to run once its own freeze list exists. An existing prediction CSV with other bytes is an error.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import glob
import hashlib
import io
import json
import re
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_head as TH  # noqa: E402  (frozen; imported only)

ROOT = TH.ROOT
OUT = TH.OUT
SEED = 0
N_CROPS = 300  # course crops per variant (150 per floor)
PART1_MODELS = ("cmp1_gercekci", "cmp1_kat1mixed")
SOURCES = ("real", "twin", "mixed")
N_GROUPS = 5
CLASSES2 = ("formwork", "concrete")
FLOOR_CODE = {"Kat_1": "1d", "Kat_2": "2d"}
LIST_COLUMNS = ("sample_id", "path", "sha256", "source", "floor", "column_id", "view_item", "split", "group", "label")
HP2 = {"in_dim": 768, "hidden": 256, "n_classes": 2, "dropout": 0.1, "optimizer": "AdamW", "lr": 1e-3,
       "weight_decay": 1e-4, "batch_size": 128, "epochs": 20,
       "loss": "class-balanced cross entropy over the classes present", "selection": "last epoch", "threads": 1,
       "device": "cpu"}


# ------------------------------------------------------------------------------------------------ helpers
def _p(*parts: str) -> str:
    return os.path.join(OUT, *parts)


def _rel(path: str) -> str:
    return os.path.relpath(os.path.abspath(path), ROOT).replace("\\", "/")


def read_list(path: str) -> list[dict]:
    rows = TH._read_csv(path)
    if not rows:
        raise ValueError(f"{path}: empty")
    if tuple(rows[0]) != LIST_COLUMNS:
        raise ValueError(f"{path}: columns {list(rows[0])} are not {list(LIST_COLUMNS)}")
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"{path}: empty or repeated sample_id")
    return rows


def join_features(feat_path: str, set_name: str, rows: list[dict], extracted_from: str, exact: bool) -> dict:
    """The feature rows of `rows`, in list order, after the id, sha256, set-name and list-hash checks."""
    ids, feats, shas, meta = TH._load_npz(feat_path)
    extractor = TH.extractor_of(meta, feat_path)
    if meta.get("set") not in (None, set_name):
        raise ValueError(f"{feat_path}: meta says set {meta.get('set')!r}, expected {set_name!r}")
    if meta.get("list_sha256") != TH.sha256_file(extracted_from):
        raise ValueError(f"{feat_path}: its meta list_sha256 is not the sha256 of {extracted_from}")
    pos = {s: i for i, s in enumerate(ids)}
    if len(pos) != len(ids):
        raise ValueError(f"{feat_path}: repeated ids")
    want = [r["sample_id"] for r in rows]
    missing = [s for s in want if s not in pos]
    if missing or (exact and len(ids) != len(want)):
        raise ValueError(f"{feat_path}: ids do not join the list one to one ({len(ids)} feature rows, {len(want)} "
                         f"list rows, {len(missing)} list rows without a feature)")
    sel = np.array([pos[s] for s in want])
    bad = [r["sample_id"] for r, i in zip(rows, sel) if not r["sha256"] or r["sha256"].lower() != shas[i]]
    if bad:
        raise ValueError(f"{feat_path}: {len(bad)} rows whose sha256 differs from the list's, e.g. {bad[:3]}")
    return {"X": feats[sel], "meta": meta, "extractor": extractor, "sha256": TH.sha256_file(feat_path)}


def real_crops(variant: str, extractor: dict, what: str) -> tuple[list[str], np.ndarray]:
    """(crop_ids in manifest order, features) of one variant, checked by train_head._real_inputs."""
    crop_ids, X, feat_path, _, meta = TH._real_inputs(OUT, variant)
    TH._same_extractor(extractor, TH.extractor_of(meta, feat_path), f"{what} vs {_rel(feat_path)}")
    if len(crop_ids) != N_CROPS:
        raise ValueError(f"variant {variant}: {len(crop_ids)} course crops, expected {N_CROPS}")
    return crop_ids, X


def write_preds(folder: str, variant: str, model: str, crop_ids, probs: np.ndarray) -> tuple[str, str]:
    if probs.shape != (len(crop_ids), 3) or not np.isfinite(probs).all():
        raise ValueError(f"{model} {variant}: bad probabilities")
    path = _p(folder, variant, f"{model}_seed{SEED}.csv")
    sha = TH.write_predictions(path, crop_ids, model, SEED, probs, frozen=True, log=lambda *a: None)
    return path, sha


def _refuse_if_frozen(part: int) -> None:
    f = _p("freeze", f"cmp_part{part}_preds.sha256")
    if os.path.exists(f):
        raise RuntimeError(f"{_rel(f)} exists: the Part {part} predictions are frozen, nothing is trained again")


# ------------------------------------------------------------------------------------------------ Part 1
def restrict(probs: np.ndarray) -> np.ndarray:
    """D30's restricted decision as probabilities: (0, p_formwork, p_concrete) renormalised to sum to 1."""
    s = probs[:, 1] + probs[:, 2]
    if not (s > 0).all():
        raise ValueError("p_formwork + p_concrete is 0 for a crop")
    out = np.zeros_like(probs)
    out[:, 1] = probs[:, 1] / s
    out[:, 2] = probs[:, 2] / s
    return out


def part1(model: str, log=print) -> dict:
    if model not in PART1_MODELS:
        raise ValueError(f"model {model!r} is not one of {PART1_MODELS}")
    _refuse_if_frozen(1)
    cmp_root = _p("cmp")
    for name in ("preds", "sim"):  # what train_head's freeze guard and split check would read under out_root
        if os.path.exists(os.path.join(cmp_root, name)):
            raise RuntimeError(f"{_rel(os.path.join(cmp_root, name))} must not exist")
    list_path = _p("cmp", "lists", f"{model}.csv")
    feat_path = _p("features", f"{model}.npz")
    rows = read_list(list_path)
    for r in rows:
        if r["label"] not in TH.CLASSES or r["split"] not in ("train", "val"):
            raise ValueError(f"{list_path}: {r['sample_id']}: label or split is not valid")
    J = join_features(feat_path, model, rows, list_path, exact=True)
    data = {"arm": model, "ids": np.array([r["sample_id"] for r in rows]), "X": J["X"],
            "y": np.array([TH.CLASSES.index(r["label"]) for r in rows], dtype=np.int64),
            "split": np.array([r["split"] for r in rows]), "feat_path": feat_path, "feat_sha256": J["sha256"],
            "feat_meta": J["meta"], "extractor": J["extractor"], "manifest_path": list_path,
            "manifest_sha256": TH.sha256_file(list_path)}
    TH.train(model, SEED, out_root=cmp_root, data=data, summary=False, log=log)
    pt, js = TH.model_paths(cmp_root, model, SEED)
    if TH.sha256_file(pt) != TH._read_json(js)["model"]["sha256"]:
        raise ValueError(f"{pt}: sha256 differs from its record")
    head, _ = TH.load_head(pt)
    out = {}
    for variant in TH.VARIANTS:
        crop_ids, X = real_crops(variant, J["extractor"], model)
        probs = TH.predict_proba(head, X)
        for folder, p in (("preds_cmp", probs), ("preds_cmp_restricted", restrict(probs))):
            path, sha = write_preds(folder, variant, model, crop_ids, p)
            out[_rel(path)] = sha
            log(f"[part1] {sha} *{_rel(path)}")
    return out


# ------------------------------------------------------------------------------------------------ Part 2
def class_weights2(y) -> np.ndarray:
    """train_head.class_weights' formula over the classes present: w_c = N / (k * n_c), k = classes present.
    An absent class gets weight 0 (it has no row, so its weight never enters the loss)."""
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=2)
    if len(counts) != 2 or counts.sum() == 0:
        raise ValueError("training rows must be non-empty with labels 0 and 1 only")
    present = counts > 0
    w = np.zeros(2, dtype=np.float32)
    w[present] = counts.sum() / (present.sum() * counts[present])
    return w


def fit2(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> dict:
    """The loop of train_head.fit with two outputs and no validation: the state dict of the last epoch."""
    TH.set_determinism(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    w = class_weights2(y)
    model = TH.MLPHead(Xt.shape[1], HP2["hidden"], HP2["n_classes"], HP2["dropout"])
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(w))
    opt = torch.optim.AdamW(model.parameters(), lr=HP2["lr"], weight_decay=HP2["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    n = len(Xt)
    for _ in range(HP2["epochs"]):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for b in range(0, n, HP2["batch_size"]):
            idx = perm[b:b + HP2["batch_size"]]
            loss = crit(model(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def load_head2(path: str) -> TH.MLPHead:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("format") != "cmp728_cmp2_head_v1" or tuple(blob["classes"]) != CLASSES2:
        raise ValueError(f"{path}: not a Part 2 head")
    a = blob["arch"]
    model = TH.MLPHead(a["in_dim"], a["hidden"], a["n_classes"], a["dropout"])
    model.load_state_dict(blob["state_dict"], strict=True)
    return model.eval()


def _crop_columns() -> dict:
    """{crop_id: column_id} of real/crops_manifest.csv, with the column_id format checked against the floor."""
    out = {}
    for r in TH._read_csv(_p("real", "crops_manifest.csv")):
        code = FLOOR_CODE.get(r["floor"])
        if code is None or not r["column_id"].startswith(code + "_"):
            raise ValueError(f"crops_manifest: {r['crop_id']}: column_id does not carry the code of its floor")
        out[r["crop_id"]] = r["column_id"]
    return out


def part2(source: str, log=print) -> dict:
    if source not in SOURCES:
        raise ValueError(f"source {source!r} is not one of {SOURCES}")
    gate = _p("freeze", "cmp_part1_preds.sha256")
    if not os.path.isfile(gate):
        raise RuntimeError(f"{_rel(gate)} does not exist: Part 2 runs only after the Part 1 predictions are frozen")
    _refuse_if_frozen(2)
    name = f"cmp2_{source}"
    list_path = _p("cmp", "lists", f"{name}.csv")
    feat_path = _p("features", f"{name}.npz")
    groups_path = _p("cmp", "lists", "groups.json")
    groups = TH._read_json(groups_path)
    crop_col = _crop_columns()
    crop_columns = set(crop_col.values())
    for col, g in groups.items():
        if not re.fullmatch(r"(1d|2d)_.+", col) or col not in crop_columns:
            raise ValueError(f"{groups_path}: a column_id is not a column_id of real/crops_manifest.csv")
        if not isinstance(g, int) or isinstance(g, bool) or not 0 <= g < N_GROUPS:
            raise ValueError(f"{groups_path}: a group is not an integer 0-{N_GROUPS - 1}")
    rows = read_list(list_path)
    for r in rows:
        sid = r["sample_id"]
        if r["floor"] not in FLOOR_CODE or not r["column_id"].startswith(FLOOR_CODE[r["floor"]] + "_"):
            raise ValueError(f"{list_path}: {sid}: floor or column_id is not valid")
        if r["column_id"] not in groups or r["group"] != str(groups[r["column_id"]]):
            raise ValueError(f"{list_path}: {sid}: its group is not the group of its column in groups.json")
        if r["label"] not in TH.CLASSES:
            raise ValueError(f"{list_path}: {sid}: the label is not a class")
    J = join_features(feat_path, name, rows, _p("cmp", "lists", f"{name}_paths.csv"), exact=False)
    if J["X"].shape[1] != HP2["in_dim"]:
        raise ValueError(f"{feat_path}: feature dimension {J['X'].shape[1]}")
    group = np.array([int(r["group"]) for r in rows])
    floor = np.array([r["floor"] for r in rows])
    column = np.array([r["column_id"] for r in rows])
    two = np.array([r["label"] in CLASSES2 for r in rows])
    y = np.array([CLASSES2.index(r["label"]) if r["label"] in CLASSES2 else -1 for r in rows], dtype=np.int64)
    log(f"[part2] {name}: rows per group and floor")
    for g in range(N_GROUPS):
        log(f"[part2]   group {g}: " + ", ".join(f"{fl} {int(((group == g) & (floor == fl)).sum())}"
                                                  for fl in FLOOR_CODE))
    list_sha, groups_sha = TH.sha256_file(list_path), TH.sha256_file(groups_path)
    heads, out = [], {}
    for g in range(N_GROUPS):
        tr = (group != g) & two
        if set(column[tr]) & {c for c, k in groups.items() if k == g}:
            raise RuntimeError(f"group {g}: a training row belongs to a test column")
        state = fit2(J["X"][tr], y[tr], SEED)
        blob = {"format": "cmp728_cmp2_head_v1",
                "arch": {k: HP2[k] for k in ("in_dim", "hidden", "n_classes", "dropout")},
                "classes": list(CLASSES2), "model": name, "group": g, "seed": SEED, "epochs": HP2["epochs"],
                "state_dict": state}
        buf = io.BytesIO()
        torch.save(blob, buf)
        base = _p("cmp", "models", f"{name}_g{g}_seed{SEED}")
        TH._atomic_bytes(base + ".pt", buf.getvalue())
        pt_sha = hashlib.sha256(buf.getvalue()).hexdigest()
        # rows per floor are counted before the two-class filter, so no count by label can be derived from them
        rec = {"model": {"path": _rel(base + ".pt"), "sha256": pt_sha}, "name": name, "group": g, "seed": SEED,
               "hyperparameters": HP2, "outputs": "index 0 and 1 in the order of cmp_train.CLASSES2",
               "rows_outside_group_per_floor": {fl: int(((group != g) & (floor == fl)).sum()) for fl in FLOOR_CODE},
               "features": {"path": _rel(feat_path), "sha256": J["sha256"], "extractor": J["extractor"]},
               "list": {"path": _rel(list_path), "sha256": list_sha},
               "groups": {"path": _rel(groups_path), "sha256": groups_sha},
               "script_sha256": TH.sha256_file(os.path.abspath(__file__)), "train_head_sha256": TH.script_sha256(),
               "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}}
        TH._atomic_json(base + ".json", rec)
        out[_rel(base + ".pt")] = pt_sha
        log(f"[part2] {pt_sha} *{_rel(base + '.pt')}")
        heads.append(load_head2(base + ".pt"))
    for variant in TH.VARIANTS:
        crop_ids, X = real_crops(variant, J["extractor"], name)
        crop_group = np.array([groups.get(crop_col[c], 0) for c in crop_ids])  # no group: group 0's model
        probs = np.zeros((len(crop_ids), 3), dtype=np.float32)  # p_starter_bars stays 0
        for g in range(N_GROUPS):
            m = crop_group == g
            if m.any():
                probs[m, 1:] = TH.predict_proba(heads[g], X[m])
        path, sha = write_preds("preds_cmp", variant, name, crop_ids, probs)
        out[_rel(path)] = sha
        log(f"[part2] {sha} *{_rel(path)}")
    return out


# ------------------------------------------------------------------------------------------------ freeze
def freeze(part: int, log=print) -> str:
    if part == 1:
        folders, names, what = ("preds_cmp", "preds_cmp_restricted"), PART1_MODELS, "Part 1 heads"
    elif part == 2:
        folders, names, what = ("preds_cmp",), ("cmp2_",), "Part 2 heads"
    else:
        raise ValueError("part must be 1 or 2")
    path = _p("freeze", f"cmp_part{part}_preds.sha256")
    if os.path.exists(path):
        raise RuntimeError(f"{_rel(path)} exists; a freeze list is never rewritten")
    models = PART1_MODELS if part == 1 else tuple(f"cmp2_{s}" for s in SOURCES)
    expected = [_p(f, v, f"{m}_seed{SEED}.csv") for f in folders for v in TH.VARIANTS for m in models]
    missing = [_rel(p) for p in expected if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"expected prediction files are missing: {missing}")
    files = sorted({p for f in folders for n in names for p in glob.glob(_p(f, "*", n + "*")) if os.path.isfile(p)},
                   key=_rel)
    lines = [f"# comparison study (D121) predictions of the {what}, written "
             f"{time.strftime('%Y-%m-%d %H:%M:%S %z')}, before any scoring"]
    lines += [f"{TH.sha256_file(p)} *{_rel(p)}" for p in files]
    TH._atomic_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))
    log(f"[freeze] {len(files)} files -> {_rel(path)} (sha256 {TH.sha256_file(path)})")
    return path


def main(argv=None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only (protocol rule 7), as train_head.main
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("part1").add_argument("--model", required=True, choices=PART1_MODELS)
    sub.add_parser("part2").add_argument("--source", required=True, choices=SOURCES)
    sub.add_parser("freeze").add_argument("--part", required=True, type=int, choices=(1, 2))
    a = ap.parse_args(argv)
    if a.cmd == "part1":
        part1(a.model)
    elif a.cmd == "part2":
        part2(a.source)
    else:
        freeze(a.part)
    return 0


if __name__ == "__main__":
    sys.exit(main())
