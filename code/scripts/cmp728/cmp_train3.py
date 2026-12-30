"""cmp_train3.py -- CMP 728 comparison study, exploratory addition (protocol D126, Section 58): a DINOv2 head
pretrained on simulator rows and then fine-tuned on real rows.

NEW file, written 2026-12-01. cmp_train.py, cmp_train2.py and train_head.py are imported, never edited. Inputs are
read under cmp_train.OUT (work/out/cmp728) through cmp_train2.load1 and load2: cmp/lists/cmp1_gercekci.csv,
cmp/lists/cmp2_real.csv, cmp/lists/groups.json, features/*.npz and real/crops_manifest.csv. This script opens no
label file; the labels it uses are the 'label' column of the round-1 lists, and it prints no label, no count by
label and no confusion matrix.

Outputs go under --out-root (default work/out/cmp728):
  preds_cmp/<noise|zero>/cmp3_ft_k<00|04|08|16|32|all>_seed<s>.csv
  cmp/r3/cmp3_ft_k00_seed<s>.pt/.json, cmp/r3/cmp3_ft_k<kk>_g<g>_seed<s>.pt/.json, freeze/cmp_r3_ft.sha256

Commands
  ft [--seeds 0 1 2] [--ks 4 8 16 32 all]
    Stage 1, per seed s: a two-output head (formwork, concrete) trained on the rows of cmp1_gercekci.csv with split
    train and one of the two classes (the simulator rows of the curve's simreal condition), with D8's settings
    (lr 1e-3, 20 epochs, dropout 0.1; fit_ft without an init state is cmp_train2.fitn). It predicts every course
    crop: cmp3_ft_k00.
    Stage 2, per k and test group g: the columns are drawn as cmp_train2.curve draws them for (s, g, k) (the same
    pool, the same draw_columns call); the head starts from the seed-s stage 1 weights and trains on the real rows
    of the drawn columns with lr 3e-4, the rest as stage 1 (batch 128, AdamW, weight decay 1e-4, class-balanced
    cross entropy over the classes present, last epoch kept, CPU, one thread, data order seeded with s). Each
    course crop is predicted by its column's group model (no group: group 0's model): cmp3_ft_k04 ... cmp3_ft_kall.
    Check of the draw: when the curve's model cmp/models/cmp3_real_k<kk>_g<g>_seed<s>.pt exists (under --out-root
    or work/out/cmp728), cmp_train.fit2 on the drawn rows must give its weights bit for bit, else an error.
  freeze
    Writes freeze/cmp_r3_ft.sha256 over the 36 prediction files (6 models x 3 seeds x 2 variants). Refuses if it
    exists or if a file is missing. ft refuses to run once it exists.
An existing prediction CSV with other bytes is an error.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import hashlib
import io
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp_train as CT  # noqa: E402  (frozen; imported only)
import cmp_train2 as T2  # noqa: E402  (frozen; imported only)
import train_head as TH  # noqa: E402  (frozen; imported only)

SEEDS = T2.SEEDS
KS = T2.KS
N_GROUPS = CT.N_GROUPS
PRE = {"n_classes": 2, "lr": 1e-3, "epochs": 20, "dropout": 0.1}  # stage 1: D8's settings
FT = {"n_classes": 2, "lr": 3e-4, "epochs": 20, "dropout": 0.1}  # stage 2: the lowest lr of D124's grid
K00 = "cmp3_ft_k00"
MODELS = (K00,) + tuple(f"cmp3_ft_{T2.k_tag(k)}" for k in KS)
FREEZE = "cmp_r3_ft.sha256"


# ------------------------------------------------------------------------------------------------ trainer
def fitn_init(seed: int, in_dim: int, n_classes: int, dropout: float) -> dict:
    """The weights cmp_train2.fitn starts from for this seed."""
    TH.set_determinism(seed)
    model = TH.MLPHead(in_dim, CT.HP2["hidden"], n_classes, dropout)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def fit_ft(X: np.ndarray, y: np.ndarray, seed: int, *, n_classes: int, lr: float, epochs: int, dropout: float,
           init_state: dict | None = None) -> dict:
    """cmp_train2.fitn's loop (copied) with a starting state: the last epoch's state dict. The head is built after
    set_determinism(seed) exactly as fitn builds it, then init_state (when given) replaces its weights, so the
    random stream of the data order and of dropout is fitn's. init_state None is fitn itself."""
    hp = CT.HP2
    TH.set_determinism(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes)
    if len(counts) != n_classes or counts.sum() == 0:
        raise ValueError(f"training rows must be non-empty with labels 0..{n_classes - 1} only")
    present = counts > 0
    w = np.zeros(n_classes, dtype=np.float32)
    w[present] = counts.sum() / (present.sum() * counts[present])
    model = TH.MLPHead(Xt.shape[1], hp["hidden"], n_classes, dropout)
    if init_state is not None:
        model.load_state_dict({k: v.detach().clone() for k, v in init_state.items()}, strict=True)
    crit = nn.CrossEntropyLoss(weight=torch.from_numpy(w))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=hp["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    n = len(Xt)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for b in range(0, n, hp["batch_size"]):
            idx = perm[b:b + hp["batch_size"]]
            loss = crit(model(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# ------------------------------------------------------------------------------------------------ rows
def column_labels(D: dict) -> dict:
    """{column: 0|1} of the columns of cmp2_real.csv that carry one of the two classes (cmp_train2.curve's col_y)."""
    col_y = {}
    for c, y, two in zip(D["column"], D["y"], D["two"]):
        if two and col_y.setdefault(c, int(y)) != int(y):
            raise ValueError("cmp2_real.csv: a column whose rows carry more than one label")
    return col_y


def curve_rows(D: dict, col_y: dict, k, seed: int, g: int) -> np.ndarray:
    """The row mask of cmp_train2.curve's real(k) set for (seed, g, k): its pool, its draw_columns call, its
    checks (copied from curve, which is left unchanged)."""
    pool = [c for c in col_y if D["groups"][c] != g]
    cols = T2.draw_columns([c for c in pool if col_y[c] == 0], [c for c in pool if col_y[c] == 1], k, seed, g)
    m = np.isin(D["column"], cols) & D["two"]
    if (D["group"][m] == g).any() or (k == "all" and not np.array_equal(m, T2._train_mask(D, g))):
        raise RuntimeError(f"ft k={k} group {g}: the training rows are not the rows they must be")
    return m


def curve_check(out_root: str, k, g: int, seed: int, X: np.ndarray, y: np.ndarray):
    """True when cmp_train.fit2 on these rows gives the weights of the curve's cmp3_real model of (seed, g, k) bit
    for bit; None when that model file is absent; an error when the weights differ."""
    name = f"cmp3_real_{T2.k_tag(k)}_g{g}_seed{seed}.pt"
    for root in dict.fromkeys((out_root, os.path.abspath(CT.OUT))):
        path = os.path.join(root, "cmp", "models", name)
        if os.path.isfile(path):
            ref = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
            mine = CT.fit2(X, y, seed)
            if list(ref) != list(mine) or not all(torch.equal(ref[key], mine[key]) for key in ref):
                raise RuntimeError(f"ft k={k} group {g} seed {seed}: the drawn rows do not give the curve's model "
                                   f"{T2._rel(path)}; the draw is not the curve's")
            return True
    return None


# ------------------------------------------------------------------------------------------------ outputs
def _guard(out_root: str) -> None:
    f = os.path.join(out_root, "freeze", FREEZE)
    if os.path.exists(f):
        raise RuntimeError(f"{T2._rel(f)} exists: the fine-tuning predictions are frozen, nothing is trained again")


def save_head(out_root: str, stem: str, name: str, seed: int, state: dict, hp: dict, rec: dict) -> dict:
    """cmp/r3/<stem>.pt (the Part 2 head format, read by cmp_train.load_head2) and its .json record."""
    full = dict(CT.HP2, **{k: hp[k] for k in ("lr", "epochs", "dropout")})
    blob = {"format": "cmp728_cmp2_head_v1", "arch": {k: full[k] for k in ("in_dim", "hidden", "n_classes", "dropout")},
            "classes": list(CT.CLASSES2), "model": name, "group": rec.get("group"), "seed": seed,
            "epochs": full["epochs"], "state_dict": state}
    buf = io.BytesIO()
    torch.save(blob, buf)
    base = os.path.join(out_root, "cmp", "r3", stem)
    TH._atomic_bytes(base + ".pt", buf.getvalue())
    ref = {"path": T2._rel(base + ".pt"), "sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
    TH._atomic_json(base + ".json", {
        "model": ref, "name": name, "seed": seed, "hyperparameters": full,
        "outputs": "index 0 and 1 in the order of cmp_train.CLASSES2", **rec,
        "script_sha256": TH.sha256_file(os.path.abspath(__file__)),
        "cmp_train2_sha256": TH.sha256_file(os.path.abspath(T2.__file__)),
        "cmp_train_sha256": TH.sha256_file(os.path.abspath(CT.__file__)), "train_head_sha256": TH.script_sha256(),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}})
    return ref


def _write(out_root: str, name: str, seed: int, D: dict, heads: list, files: dict, log) -> None:
    for variant, (crop_ids, probs) in T2.group_probs(D, heads, name).items():
        path, sha = T2.write_preds(out_root, "preds_cmp", variant, name, seed, crop_ids, probs)
        files[T2._rel(path)] = sha
        log(f"[ft] {sha} *{T2._rel(path)}")


# ------------------------------------------------------------------------------------------------ ft
def ft(out_root: str | None = None, seeds=SEEDS, ks=KS, log=print) -> dict:
    out_root = T2._root(out_root)
    _guard(out_root)
    if any(s not in SEEDS for s in seeds) or any(k not in KS for k in ks):
        raise ValueError(f"seeds must be of {SEEDS} and ks of {KS}")
    hp2 = CT.HP2
    if (hp2["lr"], hp2["epochs"], hp2["dropout"], hp2["n_classes"]) != (PRE["lr"], PRE["epochs"], PRE["dropout"], 2) \
            or (hp2["batch_size"], hp2["weight_decay"]) != (128, 1e-4):
        raise RuntimeError("cmp_train.HP2 is not D8's setting")
    D = T2.load2("real", log)
    S = T2.load1("cmp1_gercekci")
    TH._same_extractor(D["extractor"], S["extractor"], "cmp2_real vs cmp1_gercekci features")
    sim = (S["split"] == "train") & np.isin(S["y"], [TH.CLASSES.index(c) for c in CT.CLASSES2])
    Xs = S["X"][sim]
    ys = np.array([CT.CLASSES2.index(TH.CLASSES[i]) for i in S["y"][sim]], dtype=np.int64)
    col_y = column_labels(D)
    floor = np.array([r["floor"] for r in D["rows"]])
    sim_inputs = [{"path": T2._rel(S[k + "_path"]), "sha256": S[k + "_sha256"]} for k in ("manifest", "feat")]
    files, checks = {}, {}
    for seed in seeds:
        pre = fit_ft(Xs, ys, seed, **PRE)
        pre_ref = save_head(out_root, f"{K00}_seed{seed}", K00, seed, pre, PRE, {
            "training": "stage 1: the train rows of cmp1_gercekci.csv with one of the two classes; no real row",
            "inputs": sim_inputs})
        _write(out_root, K00, seed, D, [T2.head_of(pre, PRE["dropout"])] * N_GROUPS, files, log)
        for k in ks:
            name, heads = f"cmp3_ft_{T2.k_tag(k)}", []
            for g in range(N_GROUPS):
                m = curve_rows(D, col_y, k, seed, g)
                checks[f"seed{seed}_g{g}_{T2.k_tag(k)}"] = curve_check(out_root, k, g, seed, D["X"][m], D["y"][m])
                state = fit_ft(D["X"][m], D["y"][m], seed, init_state=pre, **FT)
                # for 'all' the rows are counted before the two-class filter, so no count by label follows from them
                counted = (D["group"] != g) if k == "all" else m
                save_head(out_root, f"{name}_g{g}_seed{seed}", name, seed, state, FT, {
                    "group": g, "k": k, "init": pre_ref,
                    "training": "stage 2: starts from 'init'; the real rows (cmp2_real.csv, one of the two classes) "
                                "of the columns cmp_train2.curve draws for (seed, group, k)",
                    "rows_per_floor_and_group": {fl: {str(q): int((counted & (floor == fl) & (D["group"] == q)).sum())
                                                      for q in range(N_GROUPS)} for fl in CT.FLOOR_CODE},
                    "rows_counted": "the rows of the other four groups before the two-class filter" if k == "all"
                                    else "the training rows (every row of the drawn columns)",
                    "draw_equals_curve_model": checks[f"seed{seed}_g{g}_{T2.k_tag(k)}"],
                    "inputs": D["inputs"] + sim_inputs})
                heads.append(T2.head_of(state, FT["dropout"]))
            _write(out_root, name, seed, D, heads, files, log)
    done = sum(v is True for v in checks.values())
    log(f"[ft] draws checked against the curve's cmp3_real models: {done} of {len(checks)} "
        f"(the others: model file absent)")
    return {"files": files, "curve_check": checks}


# ------------------------------------------------------------------------------------------------ freeze
def expected_files(out_root: str | None = None) -> list[str]:
    out_root = T2._root(out_root)
    return sorted((T2.pred_path(out_root, "preds_cmp", v, m, s) for v in TH.VARIANTS for m in MODELS for s in SEEDS),
                  key=T2._rel)


def freeze(out_root: str | None = None, log=print) -> str:
    out_root = T2._root(out_root)
    files = expected_files(out_root)
    path = os.path.join(out_root, "freeze", FREEZE)
    if os.path.exists(path):
        raise RuntimeError(f"{T2._rel(path)} exists; a freeze list is never rewritten")
    missing = [T2._rel(p) for p in files if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"expected prediction files are missing: {missing}")
    lines = [f"# comparison study, simulator pretraining with real fine-tuning (D126) predictions, written "
             f"{time.strftime('%Y-%m-%d %H:%M:%S %z')}, before their scoring"]
    lines += [f"{TH.sha256_file(p)} *{T2._rel(p)}" for p in files]
    TH._atomic_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))
    log(f"[freeze] {len(files)} files -> {T2._rel(path)} (sha256 {TH.sha256_file(path)})")
    return path


def main(argv=None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only (protocol rule 7), as train_head.main
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = {n: sub.add_parser(n) for n in ("ft", "freeze")}
    for p in sp.values():
        p.add_argument("--out-root", default=None, help="output root (default work/out/cmp728); tests and checks")
    sp["ft"].add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    sp["ft"].add_argument("--ks", nargs="+", type=lambda v: v if v == "all" else int(v), choices=KS, default=list(KS))
    a = ap.parse_args(argv)
    if a.cmd == "ft":
        ft(a.out_root, tuple(a.seeds), tuple(a.ks))
    else:
        freeze(a.out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
