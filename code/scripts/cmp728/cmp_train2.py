"""cmp_train2.py -- CMP 728 comparison study, second round (protocol D124): the DINOv2 heads and their predictions.

NEW file, written 2026-12-01. The frozen cmp_train.py and train_head.py are imported, never edited or copied: their
helpers (read_list, join_features, real_crops, restrict, fit2, load_head2, _crop_columns, train_head.train, ...) do
the work. Inputs are read under cmp_train.OUT (work/out/cmp728): cmp/lists/*.csv, cmp/lists/groups.json,
features/*.npz and real/crops_manifest.csv. This script opens no label file; the labels it uses are the 'label'
column of the round-1 lists, and it prints no label, no count by label and no confusion matrix.

Outputs go under --out-root (default work/out/cmp728):
  preds_cmp/<noise|zero>/<model>_seed<k>.csv, preds_cmp_restricted/... (Part 1 heads only)
  cmp/models/<name>_seed<k>.pt/.json, cmp/r2/search_<what>.json, freeze/cmp_r2_<item>.sha256

Commands
  seeds --seed 1|2
    D124 (a) 1. Part 1: cmp1_gercekci and cmp1_kat1mixed through train_head.train(model, seed, out_root=<root>/cmp,
    data=..., summary=False), the data of round 1; predictions and D30's restricted predictions. Part 2: cmp2_real,
    cmp2_twin, cmp2_mixed, one cmp_train.fit2(X, y, seed) per group on the rows of the other four groups; each
    course crop is predicted by the model of its column's group (no group: group 0's model). --seed 0 is accepted
    only with an --out-root other than work/out/cmp728 (a check that round 1's files are reproduced byte for byte).
  realtwin
    D124 (b) 5. cmp2_realtwin, seeds 0-2: Part 2 with each group's training rows = the real rows, then the twin rows.
  curve
    D124 (b) 4. For test group g, k in (4, 8, 16, 32, all), seed s in 0-2: the pool is the columns of the other four
    groups labelled with one of the two Part 2 classes (cmp2_real.csv); k columns are drawn by draw_columns with
    numpy default_rng([s, g, k]). real(k) = the real rows of the drawn columns; simreal(k) = those rows, then the
    train rows of cmp1_gercekci.csv with one of the two classes. fit2 for each: cmp3_real_k04 ... cmp3_real_kall and
    cmp3_simreal_k04 ... _kall. cmp3_real_kall must equal cmp2_real of the same seed: the training rows are asserted
    equal, and when preds_cmp/<variant>/cmp2_real_seed<s>.csv exists the predictions are compared byte for byte
    (an error if they differ).
  search [--what all|real|twin|mixed|cmp1_gercekci|cmp1_kat1mixed]
    D124 (a) 3. GRID = lr (3e-4, 1e-3, 3e-3) x epochs (10, 20, 40) x dropout (0.1, 0.3), 18 settings in that nested
    order, trained by fitn (fit2 with the setting as parameters; the last epoch kept).
    Part 2, per source: for test group g the validation group is v = (g + 1) % 5 and the other three groups train;
    every setting is trained with seed 0 and scored by the macro-F1 of v's rows over the classes present; the
    setting with the best mean over the five test groups is chosen (ties: the earlier grid entry); each group's
    model is retrained on its four groups with seeds 0-2: cmp2_<source>_hp. Record: cmp/r2/search_<source>.json.
    Part 1, per head: every setting is trained with seed 0 on the train rows (3 classes) and scored by the macro-F1
    of the validation rows; the best is retrained on the train rows with seeds 0-2: cmp1_<model>_hp (+ restricted).
    Record: cmp/r2/search_cmp1_<model>.json.
  freeze --item seeds|realtwin|curve|search
    Writes freeze/cmp_r2_<item>.sha256 over exactly that item's expected prediction files. Refuses if it exists or
    if a file is missing. A command refuses to run once its item's freeze list exists.
An existing prediction CSV or search record with other bytes is an error.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import hashlib
import io
import re
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp_train as CT  # noqa: E402  (frozen; imported only)
import train_head as TH  # noqa: E402  (frozen; imported only)

SEEDS = (0, 1, 2)
NEW_SEEDS = (1, 2)
KS = (4, 8, 16, 32, "all")
GRID = [(lr, ep, do) for lr in (3e-4, 1e-3, 3e-3) for ep in (10, 20, 40) for do in (0.1, 0.3)]
ITEMS = ("seeds", "realtwin", "curve", "search")
SEARCH_WHAT = CT.SOURCES + CT.PART1_MODELS
N_GROUPS = CT.N_GROUPS
NOLOG = lambda *a: None  # noqa: E731


# ------------------------------------------------------------------------------------------------ helpers
def _root(out_root: str | None) -> str:
    return os.path.abspath(out_root or CT.OUT)


def _rel(path: str) -> str:
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, CT.ROOT)
    except ValueError:
        return p.replace("\\", "/")
    return p.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


def k_tag(k) -> str:
    return "kall" if k == "all" else f"k{int(k):02d}"


def pred_path(out_root: str, folder: str, variant: str, model: str, seed: int) -> str:
    return os.path.join(out_root, folder, variant, f"{model}_seed{seed}.csv")


def write_preds(out_root: str, folder: str, variant: str, model: str, seed: int, crop_ids, probs) -> tuple[str, str]:
    """One prediction CSV under a seeded name; identical bytes are left alone, other bytes are an error."""
    if probs.shape != (len(crop_ids), 3) or not np.isfinite(probs).all():
        raise ValueError(f"{model} {variant}: bad probabilities")
    path = pred_path(out_root, folder, variant, model, seed)
    return path, TH.write_predictions(path, crop_ids, model, seed, probs, frozen=True, log=NOLOG)


def _write_once(path: str, data: bytes) -> None:
    if os.path.exists(path):
        with open(path, "rb") as f:
            if f.read() == data:
                return
        raise RuntimeError(f"{path} exists with other bytes; it is never rewritten")
    TH._atomic_bytes(path, data)


def _guard(item: str, out_root: str) -> None:
    f = os.path.join(out_root, "freeze", f"cmp_r2_{item}.sha256")
    if os.path.exists(f):
        raise RuntimeError(f"{_rel(f)} exists: the '{item}' predictions are frozen, nothing is trained again")


def head_of(state: dict, dropout: float) -> TH.MLPHead:
    """An eval-mode head holding `state` (sizes read from the weights)."""
    w0, w1 = state["net.0.weight"], state["net.3.weight"]
    model = TH.MLPHead(w0.shape[1], w0.shape[0], w1.shape[0], dropout)
    model.load_state_dict(state, strict=True)
    return model.eval()


def f1_present(y_true, y_pred) -> float:
    """Two-class macro-F1 over the classes present in y_true (train_head.macro_f1's per-class F1)."""
    y_true = np.asarray(y_true)
    if len(y_true) == 0:
        raise ValueError("no validation row with one of the two classes")
    per = TH.macro_f1(y_true, y_pred, 2)[1]
    return float(np.mean([per[c] for c in range(2) if (y_true == c).any()]))


def choose(means) -> int:
    """Index of the best mean; a tie goes to the earlier grid entry."""
    best = 0
    for i, m in enumerate(means):
        if m > means[best]:
            best = i
    return best


def fitn(X: np.ndarray, y: np.ndarray, seed: int, *, n_classes: int, lr: float, epochs: int, dropout: float) -> dict:
    """cmp_train.fit2 with the class count, lr, epochs and dropout as parameters: the last epoch's state dict.
    Same head, optimiser, batch size, weight decay and loop; class-balanced weights over the classes present."""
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


# ------------------------------------------------------------------------------------------------ data
def load1(model: str) -> dict:
    """The data dict of cmp_train.part1 for one Part 1 head (list order, features joined one to one)."""
    if model not in CT.PART1_MODELS:
        raise ValueError(f"model {model!r} is not one of {CT.PART1_MODELS}")
    list_path = CT._p("cmp", "lists", f"{model}.csv")
    feat_path = CT._p("features", f"{model}.npz")
    rows = CT.read_list(list_path)
    for r in rows:
        if r["label"] not in TH.CLASSES or r["split"] not in ("train", "val"):
            raise ValueError(f"{list_path}: {r['sample_id']}: label or split is not valid")
    J = CT.join_features(feat_path, model, rows, list_path, exact=True)
    return {"arm": model, "ids": np.array([r["sample_id"] for r in rows]), "X": J["X"],
            "y": np.array([TH.CLASSES.index(r["label"]) for r in rows], dtype=np.int64),
            "split": np.array([r["split"] for r in rows]), "feat_path": feat_path, "feat_sha256": J["sha256"],
            "feat_meta": J["meta"], "extractor": J["extractor"], "manifest_path": list_path,
            "manifest_sha256": TH.sha256_file(list_path)}


def load2(source: str, log=NOLOG) -> dict:
    """The Part 2 data of one source, with the checks of cmp_train.part2."""
    if source not in CT.SOURCES:
        raise ValueError(f"source {source!r} is not one of {CT.SOURCES}")
    name = f"cmp2_{source}"
    list_path = CT._p("cmp", "lists", f"{name}.csv")
    feat_path = CT._p("features", f"{name}.npz")
    groups_path = CT._p("cmp", "lists", "groups.json")
    groups = TH._read_json(groups_path)
    crop_col = CT._crop_columns()
    crop_columns = set(crop_col.values())
    for col, g in groups.items():
        if not re.fullmatch(r"(1d|2d)_.+", col) or col not in crop_columns:
            raise ValueError(f"{groups_path}: a column_id is not a column_id of real/crops_manifest.csv")
        if not isinstance(g, int) or isinstance(g, bool) or not 0 <= g < N_GROUPS:
            raise ValueError(f"{groups_path}: a group is not an integer 0-{N_GROUPS - 1}")
    rows = CT.read_list(list_path)
    for r in rows:
        sid = r["sample_id"]
        if r["floor"] not in CT.FLOOR_CODE or not r["column_id"].startswith(CT.FLOOR_CODE[r["floor"]] + "_"):
            raise ValueError(f"{list_path}: {sid}: floor or column_id is not valid")
        if r["column_id"] not in groups or r["group"] != str(groups[r["column_id"]]):
            raise ValueError(f"{list_path}: {sid}: its group is not the group of its column in groups.json")
        if r["label"] not in TH.CLASSES:
            raise ValueError(f"{list_path}: {sid}: the label is not a class")
    J = CT.join_features(feat_path, name, rows, CT._p("cmp", "lists", f"{name}_paths.csv"), exact=False)
    if J["X"].shape[1] != CT.HP2["in_dim"]:
        raise ValueError(f"{feat_path}: feature dimension {J['X'].shape[1]}")
    group = np.array([int(r["group"]) for r in rows])
    floor = np.array([r["floor"] for r in rows])
    log(f"[r2] {name}: rows per group and floor")
    for g in range(N_GROUPS):
        log(f"[r2]   group {g}: " + ", ".join(f"{fl} {int(((group == g) & (floor == fl)).sum())}"
                                               for fl in CT.FLOOR_CODE))
    return {"name": name, "rows": rows, "X": J["X"], "extractor": J["extractor"], "group": group,
            "column": np.array([r["column_id"] for r in rows]),
            "two": np.array([r["label"] in CT.CLASSES2 for r in rows]),
            "y": np.array([CT.CLASSES2.index(r["label"]) if r["label"] in CT.CLASSES2 else -1 for r in rows],
                          dtype=np.int64),
            "groups": groups, "crop_col": crop_col,
            "inputs": [{"path": _rel(p), "sha256": TH.sha256_file(p)} for p in (list_path, feat_path, groups_path)]}


def _train_mask(D: dict, g: int) -> np.ndarray:
    tr = (D["group"] != g) & D["two"]
    if set(D["column"][tr]) & {c for c, k in D["groups"].items() if k == g}:
        raise RuntimeError(f"group {g}: a training row belongs to a test column")
    return tr


# ------------------------------------------------------------------------------------------------ Part 2 outputs
def save_head2(out_root: str, name: str, g: int, seed: int, state: dict, hp: dict, inputs: list, note: str) -> str:
    """cmp/models/<name>_g<g>_seed<seed>.pt (the round-1 Part 2 format) and its .json record; the .pt sha256."""
    blob = {"format": "cmp728_cmp2_head_v1", "arch": {k: hp[k] for k in ("in_dim", "hidden", "n_classes", "dropout")},
            "classes": list(CT.CLASSES2), "model": name, "group": g, "seed": seed, "epochs": hp["epochs"],
            "state_dict": state}
    buf = io.BytesIO()
    torch.save(blob, buf)
    base = os.path.join(out_root, "cmp", "models", f"{name}_g{g}_seed{seed}")
    TH._atomic_bytes(base + ".pt", buf.getvalue())
    sha = hashlib.sha256(buf.getvalue()).hexdigest()
    TH._atomic_json(base + ".json", {
        "model": {"path": _rel(base + ".pt"), "sha256": sha}, "name": name, "group": g, "seed": seed,
        "hyperparameters": hp, "outputs": "index 0 and 1 in the order of cmp_train.CLASSES2", "training": note,
        "inputs": inputs, "script_sha256": TH.sha256_file(os.path.abspath(__file__)),
        "cmp_train_sha256": TH.sha256_file(os.path.abspath(CT.__file__)), "train_head_sha256": TH.script_sha256(),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}})
    return sha


def group_probs(D: dict, heads: list, what: str) -> dict:
    """{variant: (crop_ids, probs)}: each course crop by the head of its column's group (no group: group 0)."""
    out = {}
    for variant in TH.VARIANTS:
        crop_ids, X = CT.real_crops(variant, D["extractor"], what)
        crop_group = np.array([D["groups"].get(D["crop_col"][c], 0) for c in crop_ids])
        probs = np.zeros((len(crop_ids), 3), dtype=np.float32)  # p_starter_bars stays 0
        for g in range(N_GROUPS):
            m = crop_group == g
            if m.any():
                probs[m, 1:] = TH.predict_proba(heads[g], X[m])
        out[variant] = (crop_ids, probs)
    return out


def run2(out_root: str, name: str, seed: int, D: dict, train_sets: list, hp: dict, inputs: list, note: str,
         trainer=None, log=print) -> dict:
    """Train the five group heads of one Part 2 style model and write its out-of-fold predictions.
    train_sets[g] = (X, y); trainer(X, y, seed) defaults to cmp_train.fit2."""
    heads, out = [], {}
    for g in range(N_GROUPS):
        X, y = train_sets[g]
        state = trainer(X, y, seed) if trainer else CT.fit2(X, y, seed)
        save_head2(out_root, name, g, seed, state, hp, inputs, note)
        heads.append(head_of(state, hp["dropout"]))
    for variant, (crop_ids, probs) in group_probs(D, heads, name).items():
        path, sha = write_preds(out_root, "preds_cmp", variant, name, seed, crop_ids, probs)
        out[_rel(path)] = sha
        log(f"[r2] {sha} *{_rel(path)}")
    return out


# ------------------------------------------------------------------------------------------------ Part 1 outputs
def write_part1(out_root: str, model: str, seed: int, head, extractor: dict, log=print) -> dict:
    out = {}
    for variant in TH.VARIANTS:
        crop_ids, X = CT.real_crops(variant, extractor, model)
        probs = TH.predict_proba(head, X)
        for folder, p in (("preds_cmp", probs), ("preds_cmp_restricted", CT.restrict(probs))):
            path, sha = write_preds(out_root, folder, variant, model, seed, crop_ids, p)
            out[_rel(path)] = sha
            log(f"[r2] {sha} *{_rel(path)}")
    return out


# ------------------------------------------------------------------------------------------------ seeds
def seeds(seed: int, out_root: str | None = None, log=print) -> dict:
    out_root = _root(out_root)
    if seed not in SEEDS:
        raise ValueError(f"seed {seed!r} is not one of {SEEDS}")
    if seed == 0 and os.path.normcase(out_root) == os.path.normcase(os.path.abspath(CT.OUT)):
        raise RuntimeError("seed 0 is round 1's seed: it is run only as a check, with another --out-root")
    _guard("seeds", out_root)
    cmp_root = os.path.join(out_root, "cmp")
    for name in ("preds", "sim"):  # what train_head's freeze guard and split check would read under out_root
        if os.path.exists(os.path.join(cmp_root, name)):
            raise RuntimeError(f"{_rel(os.path.join(cmp_root, name))} must not exist")
    out = {}
    for model in CT.PART1_MODELS:
        data = load1(model)
        TH.train(model, seed, out_root=cmp_root, data=data, summary=False, log=log)
        pt, js = TH.model_paths(cmp_root, model, seed)
        if TH.sha256_file(pt) != TH._read_json(js)["model"]["sha256"]:
            raise ValueError(f"{pt}: sha256 differs from its record")
        head, _ = TH.load_head(pt)
        out.update(write_part1(out_root, model, seed, head, data["extractor"], log))
    for source in CT.SOURCES:
        D = load2(source, log)
        sets = [(D["X"][tr], D["y"][tr]) for tr in (_train_mask(D, g) for g in range(N_GROUPS))]
        out.update(run2(out_root, D["name"], seed, D, sets, CT.HP2, D["inputs"],
                        "rows of the other four groups with one of the two classes (round 1's Part 2)", log=log))
    return out


# ------------------------------------------------------------------------------------------------ realtwin
def realtwin(out_root: str | None = None, seeds=SEEDS, log=print) -> dict:
    out_root = _root(out_root)
    _guard("realtwin", out_root)
    R, T = load2("real", log), load2("twin", log)
    TH._same_extractor(R["extractor"], T["extractor"], "cmp2_real vs cmp2_twin features")
    sets = []
    for g in range(N_GROUPS):
        a, b = _train_mask(R, g), _train_mask(T, g)
        sets.append((np.concatenate([R["X"][a], T["X"][b]]), np.concatenate([R["y"][a], T["y"][b]])))
    out = {}
    for seed in seeds:
        out.update(run2(out_root, "cmp2_realtwin", seed, R, sets, CT.HP2, R["inputs"] + T["inputs"],
                        "per group: the real rows, then the twin rows, of the other four groups", log=log))
    return out


# ------------------------------------------------------------------------------------------------ curve
def draw_columns(formwork_cols, concrete_cols, k, seed: int, g: int) -> list[str]:
    """The drawn training columns, sorted. 'all', or a pool of at most k columns: the whole pool. Otherwise
    n_f = max(1, round(k * share_f)) of the first class when the pool has any (else 0), the rest of the second,
    each clipped to what the pool holds; drawn without replacement from the sorted ids with
    numpy default_rng([seed, g, k]), the first class first."""
    F, C = sorted(formwork_cols), sorted(concrete_cols)
    n = len(F) + len(C)
    if k == "all" or k >= n:
        return sorted(F + C)
    n_f = min(len(F), max(1, round(k * len(F) / n))) if F else 0
    n_c = min(len(C), k - n_f)
    n_f = min(len(F), k - n_c)
    rng = np.random.default_rng([seed, g, k])
    drawn = []
    for cols, m in ((F, n_f), (C, n_c)):
        if m:
            drawn += rng.choice(np.array(cols), m, replace=False).tolist()
    return sorted(drawn)


def curve(out_root: str | None = None, seeds=SEEDS, ks=KS, log=print) -> dict:
    out_root = _root(out_root)
    _guard("curve", out_root)
    D = load2("real", log)
    S = load1("cmp1_gercekci")
    TH._same_extractor(D["extractor"], S["extractor"], "cmp2_real vs cmp1_gercekci features")
    sim = (S["split"] == "train") & np.isin(S["y"], [TH.CLASSES.index(c) for c in CT.CLASSES2])
    Xs = S["X"][sim]
    ys = np.array([CT.CLASSES2.index(TH.CLASSES[i]) for i in S["y"][sim]], dtype=np.int64)
    col_y = {}
    for c, y, two in zip(D["column"], D["y"], D["two"]):
        if two and col_y.setdefault(c, int(y)) != int(y):
            raise ValueError("cmp2_real.csv: a column whose rows carry more than one label")
    # columns are counted from groups.json before any label filter, so no count by label can be derived from them
    log(f"[curve] columns of groups.json outside each test group: "
        + ", ".join(f"g{g} {sum(v != g for v in D['groups'].values())}" for g in range(N_GROUPS)))
    sim_inputs = [{"path": _rel(S[k + "_path"]), "sha256": S[k + "_sha256"]} for k in ("manifest", "feat")]
    files, same = {}, {}
    for k in ks:
        for seed in seeds:
            real_sets = []
            for g in range(N_GROUPS):
                pool = [c for c in col_y if D["groups"][c] != g]
                cols = draw_columns([c for c in pool if col_y[c] == 0], [c for c in pool if col_y[c] == 1], k, seed, g)
                m = np.isin(D["column"], cols) & D["two"]
                if (D["group"][m] == g).any() or (k == "all" and not np.array_equal(m, _train_mask(D, g))):
                    raise RuntimeError(f"curve k={k} group {g}: the training rows are not the rows they must be")
                real_sets.append((D["X"][m], D["y"][m]))
            sim_sets = [(np.concatenate([X, Xs]), np.concatenate([y, ys])) for X, y in real_sets]
            note = f"k={k}: columns drawn from the other four groups with numpy default_rng([seed, group, k])"
            files.update(run2(out_root, f"cmp3_real_{k_tag(k)}", seed, D, real_sets, CT.HP2, D["inputs"],
                              note + "; their real rows", log=log))
            files.update(run2(out_root, f"cmp3_simreal_{k_tag(k)}", seed, D, sim_sets, CT.HP2,
                              D["inputs"] + sim_inputs, note + "; their real rows, then cmp1_gercekci's train rows "
                              "with one of the two classes", log=log))
            if k == "all":
                same[str(seed)] = _kall_check(out_root, seed)
                log(f"[curve] cmp3_real_kall equals cmp2_real, seed {seed}: {same[str(seed)]}"
                    + ("" if same[str(seed)] else " (cmp2_real's file is absent, only the training rows were checked)"))
    return {"files": files, "kall_equals_cmp2_real": same}


def _kall_check(out_root: str, seed: int):
    """True when cmp3_real_kall's files equal cmp2_real's of this seed apart from the model name; None when
    cmp2_real's files are absent; an error when they differ."""
    found = None
    for variant in TH.VARIANTS:
        with open(pred_path(out_root, "preds_cmp", variant, "cmp3_real_kall", seed), "rb") as f:
            mine = f.read().replace(b",cmp3_real_kall,", b",cmp2_real,")
        for root in dict.fromkeys((out_root, os.path.abspath(CT.OUT))):
            ref = pred_path(root, "preds_cmp", variant, "cmp2_real", seed)
            if os.path.isfile(ref):
                with open(ref, "rb") as f:
                    if f.read() != mine:
                        raise RuntimeError(f"cmp3_real_kall seed {seed} ({variant}) differs from {_rel(ref)}")
                found = True
    return found


# ------------------------------------------------------------------------------------------------ search
def _hp_dict(lr: float, epochs: int, dropout: float) -> dict:
    return {"lr": lr, "epochs": epochs, "dropout": dropout}


def nested_masks(group: np.ndarray, two: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray]:
    """(training rows, validation rows) of test group g: v = (g + 1) % 5 validates, the other three groups train."""
    v = (g + 1) % N_GROUPS
    return (group != g) & (group != v) & two, (group == v) & two


def _record(out_root: str, what: str, rec: dict, log) -> None:
    path = os.path.join(out_root, "cmp", "r2", f"search_{what}.json")
    rec = dict(rec, grid=[_hp_dict(*s) for s in GRID], chosen=_hp_dict(*GRID[rec["chosen_index"]]),
               seed=0, selection="best mean validation macro-F1, ties to the earlier grid entry; last epoch kept",
               script_sha256=TH.sha256_file(os.path.abspath(__file__)))
    _write_once(path, TH._json_bytes(rec))
    log(f"[search] {what}: chosen setting {rec['chosen_index']} {rec['chosen']} -> {_rel(path)} "
        f"(sha256 {TH.sha256_file(path)})")


def search2(source: str, out_root: str | None = None, seeds=SEEDS, log=print) -> dict:
    out_root = _root(out_root)
    _guard("search", out_root)
    D = load2(source, log)
    X, y = D["X"], D["y"]
    scores = []
    for i, (lr, ep, do) in enumerate(GRID):
        row = []
        for g in range(N_GROUPS):
            tr, va = nested_masks(D["group"], D["two"], g)
            if (D["group"][tr] == g).any() or (tr & va).any() or (D["group"][va] == g).any():
                raise RuntimeError(f"group {g}: the nested split is not disjoint")
            state = fitn(X[tr], y[tr], 0, n_classes=2, lr=lr, epochs=ep, dropout=do)
            row.append(f1_present(y[va], TH.predict_proba(head_of(state, do), X[va]).argmax(1)))
        scores.append(row)
        log(f"[search] {D['name']} setting {i:2d} lr {lr:g} epochs {ep} dropout {do:g}: mean validation macro-F1 "
            f"{float(np.mean(row)):.4f}")
    means = [float(np.mean(r)) for r in scores]
    best = choose(means)
    _record(out_root, source, {
        "model": D["name"] + "_hp", "val_macro_f1": scores, "mean": means, "chosen_index": best,
        "validation": "test group g: group (g + 1) % 5 validates on its own rows of this source, the other three "
                      "groups train; two-class macro-F1 over the classes present; val_macro_f1[setting][g]",
        "inputs": D["inputs"]}, log)
    lr, ep, do = GRID[best]
    hp = dict(CT.HP2, lr=lr, epochs=ep, dropout=do)
    sets = [(X[tr], y[tr]) for tr in (_train_mask(D, g) for g in range(N_GROUPS))]
    out = {}
    for seed in seeds:
        out.update(run2(out_root, D["name"] + "_hp", seed, D, sets, hp, D["inputs"],
                        f"rows of the other four groups; the setting chosen in cmp/r2/search_{source}.json",
                        trainer=lambda A, b, s: fitn(A, b, s, n_classes=2, lr=lr, epochs=ep, dropout=do), log=log))
    return out


def search1(model: str, out_root: str | None = None, seeds=SEEDS, log=print) -> dict:
    out_root = _root(out_root)
    _guard("search", out_root)
    data = load1(model)
    tr, va = data["split"] == "train", data["split"] == "val"
    if not tr.any() or not va.any():
        raise ValueError(f"{model}: needs both train and val rows")
    Xt, yt, Xv, yv = data["X"][tr], data["y"][tr], data["X"][va], data["y"][va]

    def val_f1(state, do) -> float:
        return TH.macro_f1(yv, TH.predict_proba(head_of(state, do), Xv).argmax(1), 3)[0]

    scores = []
    for i, (lr, ep, do) in enumerate(GRID):
        scores.append(val_f1(fitn(Xt, yt, 0, n_classes=3, lr=lr, epochs=ep, dropout=do), do))
        log(f"[search] {model} setting {i:2d} lr {lr:g} epochs {ep} dropout {do:g}: validation macro-F1 "
            f"{scores[-1]:.4f}")
    best = choose(scores)
    inputs = [{"path": _rel(data[k + "_path"]), "sha256": data[k + "_sha256"]} for k in ("manifest", "feat")]
    _record(out_root, model, {
        "model": model + "_hp", "val_macro_f1": scores, "mean": scores, "chosen_index": best,
        "validation": "trained on the list's train rows, three-class macro-F1 of its validation rows; "
                      "val_macro_f1[setting]", "inputs": inputs}, log)
    lr, ep, do = GRID[best]
    hp = dict(TH.HP, lr=lr, epochs=ep, dropout=do, selection="last epoch",
              loss="class-balanced cross entropy over the classes present")
    name, out = model + "_hp", {}
    for seed in seeds:
        state = fitn(Xt, yt, seed, n_classes=3, lr=lr, epochs=ep, dropout=do)
        f1 = val_f1(state, do)
        blob = {"format": "cmp728_head_v1", "arch": {k: hp[k] for k in ("in_dim", "hidden", "n_classes", "dropout")},
                "classes": list(TH.CLASSES), "arm": name, "seed": int(seed), "best_epoch": int(ep),
                "val_macro_f1": f1, "state_dict": state}
        buf = io.BytesIO()
        torch.save(blob, buf)
        pt, js = TH.model_paths(os.path.join(out_root, "cmp"), name, seed)
        TH._atomic_bytes(pt, buf.getvalue())
        TH._atomic_json(js, {
            "model": {"path": _rel(pt), "sha256": TH.sha256_file(pt)}, "name": name, "seed": int(seed),
            "hyperparameters": hp, "val_macro_f1": f1, "training": "the list's train rows only; the setting chosen "
            f"in cmp/r2/search_{model}.json; the last epoch kept", "inputs": inputs,
            "script_sha256": TH.sha256_file(os.path.abspath(__file__)), "train_head_sha256": TH.script_sha256(),
            "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}})
        head, _ = TH.load_head(pt)
        out.update(write_part1(out_root, name, seed, head, data["extractor"], log))
    return out


# ------------------------------------------------------------------------------------------------ freeze
def expected_files(item: str, out_root: str | None = None) -> list[str]:
    """The prediction files of one item (both variants; restricted too for the Part 1 heads), sorted."""
    out_root = _root(out_root)
    p1, p2 = list(CT.PART1_MODELS), [f"cmp2_{s}" for s in CT.SOURCES]
    if item == "seeds":
        main, res, sds = p1 + p2, p1, NEW_SEEDS
    elif item == "realtwin":
        main, res, sds = ["cmp2_realtwin"], [], SEEDS
    elif item == "curve":
        main, res, sds = [f"cmp3_{c}_{k_tag(k)}" for c in ("real", "simreal") for k in KS], [], SEEDS
    elif item == "search":
        main, res, sds = [m + "_hp" for m in p1 + p2], [m + "_hp" for m in p1], SEEDS
    else:
        raise ValueError(f"item {item!r} is not one of {ITEMS}")
    files = [pred_path(out_root, folder, v, m, s) for folder, models in (("preds_cmp", main),
                                                                          ("preds_cmp_restricted", res))
             for v in TH.VARIANTS for m in models for s in sds]
    return sorted(files, key=_rel)


def freeze(item: str, out_root: str | None = None, log=print) -> str:
    out_root = _root(out_root)
    files = expected_files(item, out_root)
    path = os.path.join(out_root, "freeze", f"cmp_r2_{item}.sha256")
    if os.path.exists(path):
        raise RuntimeError(f"{_rel(path)} exists; a freeze list is never rewritten")
    missing = [_rel(p) for p in files if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"expected prediction files are missing: {missing}")
    lines = [f"# comparison study, second round (D124) predictions of '{item}', written "
             f"{time.strftime('%Y-%m-%d %H:%M:%S %z')}, before any second-round scoring"]
    lines += [f"{TH.sha256_file(p)} *{_rel(p)}" for p in files]
    TH._atomic_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))
    log(f"[freeze] {len(files)} files -> {_rel(path)} (sha256 {TH.sha256_file(path)})")
    return path


def main(argv=None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only (protocol rule 7), as train_head.main
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = {n: sub.add_parser(n) for n in ("seeds", "realtwin", "curve", "search", "freeze")}
    for p in sp.values():
        p.add_argument("--out-root", default=None, help="output root (default work/out/cmp728); tests and checks")
    sp["seeds"].add_argument("--seed", required=True, type=int, choices=SEEDS)
    sp["search"].add_argument("--what", default="all", choices=("all",) + SEARCH_WHAT)
    sp["freeze"].add_argument("--item", required=True, choices=ITEMS)
    a = ap.parse_args(argv)
    if a.cmd == "seeds":
        seeds(a.seed, a.out_root)
    elif a.cmd == "realtwin":
        realtwin(a.out_root)
    elif a.cmd == "curve":
        curve(a.out_root)
    elif a.cmd == "search":
        for what in (SEARCH_WHAT if a.what == "all" else (a.what,)):
            (search2 if what in CT.SOURCES else search1)(what, a.out_root)
    else:
        freeze(a.item, a.out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
