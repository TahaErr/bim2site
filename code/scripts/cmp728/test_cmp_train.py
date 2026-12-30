"""test_cmp_train.py -- tests of cmp_train.py (protocol D121). Synthetic features and lists in temp folders only.

Run: PYTHONIOENCODING=utf-8 python -B -m pytest scripts/cmp728/test_cmp_train.py -q -p no:cacheprovider
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp_train as CT  # noqa: E402
import train_head as TH  # noqa: E402

LABEL_WORDS = ("starter_bars", "formwork", "concrete", "mixed_unclear", "not_a_column")
META = {"sha256": {"checkpoint": "c" * 64, "hub:a.py": "h" * 64}, "preprocess": {"version": 1},
        "precision": "fp32", "feature": "f", "dim": 768}
# labelled columns -> group; 2d_X and 1d_X have crops but no group
GROUPS = {"1d_A": 0, "1d_B": 1, "1d_C": 2, "1d_D": 3, "1d_E": 4,
          "2d_A": 0, "2d_B": 1, "2d_C": 2, "2d_D": 3, "2d_E": 4}
COL_LABEL = {"1d_A": "concrete", "1d_B": "concrete", "1d_C": "concrete", "1d_D": "concrete", "1d_E": "starter_bars",
             "2d_A": "formwork", "2d_B": "concrete", "2d_C": "formwork", "2d_D": "concrete", "2d_E": "formwork"}
CROP_COLUMNS = sorted(GROUPS) + ["1d_X", "2d_X"]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def feat_of(rng, label: str | None, n: int) -> np.ndarray:
    X = rng.normal(0, 0.3, size=(n, 768)).astype(np.float32)
    if label is not None:
        X[:, 10 + TH.CLASSES.index(label)] += 3.0
    return X


def write_npz(path: str, ids, X, shas, set_name: str, list_path: str | None = None) -> None:
    meta = dict(META, set=set_name)
    if list_path:
        meta["list_sha256"] = TH.sha256_file(list_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, ids=np.array(ids), feats=X, sha256=np.array(shas), meta=np.array(json.dumps(meta)))


def write_list(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CT.LIST_COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CT.LIST_COLUMNS})


def read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture()
def site(tmp_path, monkeypatch):
    """A temp project root with the real-crop manifest and features of both variants."""
    root = str(tmp_path)
    out = os.path.join(root, "work", "out", "cmp728")
    monkeypatch.setattr(CT, "ROOT", root)
    monkeypatch.setattr(CT, "OUT", out)
    monkeypatch.setattr(CT, "N_CROPS", len(CROP_COLUMNS))
    rng = np.random.default_rng(1)
    rows = []
    for variant in TH.VARIANTS:
        ids, shas = [], []
        for col in CROP_COLUMNS:
            cid = f"{variant}_{col}_tour0"
            s = sha_bytes(cid.encode())
            rows.append({"crop_id": cid, "variant": variant, "floor": "Kat_1" if col.startswith("1d") else "Kat_2",
                         "column_id": col, "sha256": s})
            ids.append(cid)
            shas.append(s)
        X = np.concatenate([feat_of(rng, COL_LABEL.get(c, "concrete"), 1) for c in CROP_COLUMNS])
        write_npz(os.path.join(out, "features", f"real_{variant}.npz"), ids[::-1], X[::-1], shas[::-1],
                  f"real_{variant}")
    os.makedirs(os.path.join(out, "real"), exist_ok=True)
    with open(os.path.join(out, "real", "crops_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return out


def make_part1(out: str, model: str = "cmp1_gercekci") -> list[dict]:
    rng = np.random.default_rng(2)
    rows, feats = [], []
    for i in range(90):
        label = TH.CLASSES[i % 3]
        sid = f"g_{i:03d}"
        rows.append({"sample_id": sid, "path": f"C:/x/{sid}.jpg", "sha256": sha_bytes(sid.encode()),
                     "source": "gercekci-v2", "split": "val" if i % 5 == 0 else "train", "label": label})
        feats.append(feat_of(rng, label, 1))
    lst = os.path.join(out, "cmp", "lists", f"{model}.csv")
    write_list(lst, rows)
    order = list(range(len(rows)))[::-1]  # the feature file has another row order than the list
    write_npz(os.path.join(out, "features", f"{model}.npz"), [rows[i]["sample_id"] for i in order],
              np.concatenate(feats)[order], [rows[i]["sha256"] for i in order], model, lst)
    return rows


def make_part2(out: str, source: str = "real", freeze: bool = True, extra: int = 3) -> list[dict]:
    """A labelled, grouped list (6 views per column), its features (plus `extra` unlabelled views), groups.json."""
    rng = np.random.default_rng(3)
    lists = os.path.join(out, "cmp", "lists")
    rows, feats = [], []
    for col in sorted(GROUPS):
        for v in range(6):
            sid = f"real_{col}_t{v}"
            rows.append({"sample_id": sid, "path": f"C:/x/{sid}.jpg", "sha256": sha_bytes(sid.encode()),
                         "source": "real", "floor": "Kat_1" if col.startswith("1d") else "Kat_2", "column_id": col,
                         "view_item": f"{col}_t{v}", "group": str(GROUPS[col]), "label": COL_LABEL[col]})
            feats.append(feat_of(rng, COL_LABEL[col], 1))
    X = np.concatenate(feats)
    X[:, 0] = np.arange(len(rows))  # a marker: feature 0 is the row's index in the list
    write_list(os.path.join(lists, f"cmp2_{source}.csv"), rows)
    paths_rows = [dict(r, group="", label="") for r in rows] + [
        {"sample_id": f"real_2d_X_t{v}", "path": "C:/x/u.jpg", "sha256": sha_bytes(b"u%d" % v), "source": "real",
         "floor": "Kat_2", "column_id": "2d_X", "view_item": f"2d_X_t{v}"} for v in range(extra)]
    paths_list = os.path.join(lists, f"cmp2_{source}_paths.csv")
    write_list(paths_list, paths_rows)
    Xall = np.concatenate([X, feat_of(rng, None, extra)]) if extra else X
    write_npz(os.path.join(out, "features", f"cmp2_{source}.npz"), [r["sample_id"] for r in paths_rows], Xall,
              [r["sha256"] for r in paths_rows], f"cmp2_{source}", paths_list)
    with open(os.path.join(lists, "groups.json"), "w", encoding="utf-8") as f:
        json.dump(GROUPS, f)
    if freeze:
        os.makedirs(os.path.join(out, "freeze"), exist_ok=True)
        with open(os.path.join(out, "freeze", "cmp_part1_preds.sha256"), "w") as f:
            f.write("# test\n")
    return rows


def check_pred_format(path: str, model: str, variant: str) -> list[dict]:
    with open(path, "rb") as f:
        raw = f.read()
    assert b"\r" not in raw
    rows = read_csv(path)
    assert tuple(rows[0]) == TH.PRED_COLUMNS
    assert [r["crop_id"] for r in rows] == [f"{variant}_{c}_tour0" for c in CROP_COLUMNS]  # manifest order
    for r in rows:
        assert r["model"] == model and r["seed"] == "0" and r["pred"] in TH.CLASSES
        p = [float(r[f"p_{c}"]) for c in TH.CLASSES]
        assert abs(sum(p) - 1) < 1e-5
    return rows


# ---------------------------------------------------------------------------------------------------- Part 1
def test_part1_trains_with_frozen_trainer_into_the_temp_root(site, monkeypatch):
    make_part1(site)
    calls = []
    real_train = TH.train

    def spy(arm, seed, **kw):
        calls.append((arm, seed, kw["out_root"], kw["summary"], kw["data"]))
        return real_train(arm, seed, **kw)

    monkeypatch.setattr(CT.TH, "train", spy)
    CT.part1("cmp1_gercekci", log=lambda *a: None)
    arm, seed, out_root, summary, data = calls[0]
    assert (arm, seed, summary) == ("cmp1_gercekci", 0, False)
    assert os.path.abspath(out_root) == os.path.abspath(os.path.join(site, "cmp"))
    assert data["y"].tolist() == [i % 3 for i in range(90)]  # list order, labels mapped to train_head.CLASSES
    assert data["split"].tolist() == ["val" if i % 5 == 0 else "train" for i in range(90)]
    assert np.argmax(data["X"][:, 10:13], axis=1).tolist() == data["y"].tolist()  # features joined by id
    assert os.path.isfile(os.path.join(site, "cmp", "models", "cmp1_gercekci_seed0.pt"))
    rec = json.load(open(os.path.join(site, "cmp", "models", "cmp1_gercekci_seed0.json"), encoding="utf-8"))
    assert rec["hyperparameters"] == json.loads(json.dumps(TH.HP))
    # nothing under the registered folder names, no summary, no index
    for name in ("models", "sim", "preds", "preds_sim"):
        assert not os.path.exists(os.path.join(site, name))
    assert sorted(os.listdir(os.path.join(site, "cmp", "models"))) == ["cmp1_gercekci_seed0.json",
                                                                       "cmp1_gercekci_seed0.pt"]


def test_part1_predictions_and_restricted_decision(site):
    make_part1(site)
    CT.part1("cmp1_gercekci", log=lambda *a: None)
    model, _ = TH.load_head(os.path.join(site, "cmp", "models", "cmp1_gercekci_seed0.pt"))
    for variant in TH.VARIANTS:
        rows = check_pred_format(os.path.join(site, "preds_cmp", variant, "cmp1_gercekci_seed0.csv"),
                                 "cmp1_gercekci", variant)
        ids, X, *_ = TH._real_inputs(site, variant)
        probs = TH.predict_proba(model, X)
        res = check_pred_format(os.path.join(site, "preds_cmp_restricted", variant, "cmp1_gercekci_seed0.csv"),
                                "cmp1_gercekci", variant)
        for r, q, p in zip(rows, res, probs):
            assert [float(r[f"p_{c}"]) for c in TH.CLASSES] == pytest.approx(p.tolist(), abs=1e-6)
            assert r["pred"] == TH.CLASSES[int(np.argmax(p))]
            assert float(q["p_starter_bars"]) == 0.0
            assert float(q["p_formwork"]) == pytest.approx(p[1] / (p[1] + p[2]), abs=1e-6)
            assert float(q["p_concrete"]) == pytest.approx(p[2] / (p[1] + p[2]), abs=1e-6)
            assert q["pred"] == ("formwork" if p[1] >= p[2] else "concrete")


def test_restrict_rule():
    p = np.array([[0.8, 0.05, 0.15], [0.2, 0.4, 0.4], [0.9, 0.06, 0.04]], dtype=np.float32)
    r = CT.restrict(p)
    assert r[:, 0].tolist() == [0, 0, 0]
    assert r[0].tolist() == pytest.approx([0, 0.25, 0.75])
    assert r[1].tolist() == pytest.approx([0, 0.5, 0.5])
    rows = list(csv.DictReader(TH.predictions_csv(["a", "b", "c"], "m", 0, r).decode().splitlines()))
    assert [x["pred"] for x in rows] == ["concrete", "formwork", "formwork"]  # a tie goes to formwork


def test_part1_refuses_bad_joins(site):
    rows = make_part1(site)
    lst = os.path.join(site, "cmp", "lists", "cmp1_gercekci.csv")
    feat = os.path.join(site, "features", "cmp1_gercekci.npz")
    X = np.zeros((len(rows), 768), np.float32)
    ids, shas = [r["sample_id"] for r in rows], [r["sha256"] for r in rows]
    write_npz(feat, ids[:-1], X[:-1], shas[:-1], "cmp1_gercekci", lst)  # a list row without a feature
    with pytest.raises(ValueError, match="one to one"):
        CT.part1("cmp1_gercekci", log=lambda *a: None)
    write_npz(feat, ids + ["extra"], np.zeros((len(rows) + 1, 768), np.float32), shas + ["0" * 64], "cmp1_gercekci",
              lst)  # a feature without a list row
    with pytest.raises(ValueError, match="one to one"):
        CT.part1("cmp1_gercekci", log=lambda *a: None)
    write_npz(feat, ids, X, shas[1:] + shas[:1], "cmp1_gercekci", lst)
    with pytest.raises(ValueError, match="sha256"):
        CT.part1("cmp1_gercekci", log=lambda *a: None)
    write_npz(feat, ids, X, shas, "cmp1_gercekci", os.path.join(site, "real", "crops_manifest.csv"))
    with pytest.raises(ValueError, match="list_sha256"):
        CT.part1("cmp1_gercekci", log=lambda *a: None)
    with pytest.raises(ValueError):
        CT.part1("plain", log=lambda *a: None)  # a registered arm name is never accepted
    assert not os.path.exists(os.path.join(site, "cmp", "models"))


def test_part1_refuses_after_its_freeze(site):
    make_part1(site)
    os.makedirs(os.path.join(site, "freeze"))
    open(os.path.join(site, "freeze", "cmp_part1_preds.sha256"), "w").close()
    with pytest.raises(RuntimeError, match="frozen"):
        CT.part1("cmp1_gercekci", log=lambda *a: None)


# ---------------------------------------------------------------------------------------------------- Part 2
def test_part2_refuses_without_the_part1_freeze(site):
    make_part2(site, freeze=False)
    with pytest.raises(RuntimeError, match="cmp_part1_preds.sha256"):
        CT.part2("real", log=lambda *a: None)
    assert not os.path.exists(os.path.join(site, "cmp", "models"))
    assert not os.path.exists(os.path.join(site, "preds_cmp"))


def test_part2_group_models_never_see_their_group(site, monkeypatch):
    rows = make_part2(site)
    seen = []
    real_fit2 = CT.fit2

    def spy(X, y, seed=0):
        seen.append((X[:, 0].astype(int).tolist(), np.asarray(y).tolist()))
        return real_fit2(X, y, seed)

    monkeypatch.setattr(CT, "fit2", spy)
    CT.part2("real", log=lambda *a: None)
    assert len(seen) == 5
    for g, (idx, y) in enumerate(seen):
        want = [i for i, r in enumerate(rows) if int(r["group"]) != g and r["label"] in ("formwork", "concrete")]
        assert idx == want
        assert all(int(rows[i]["group"]) != g for i in idx)
        assert y == [("formwork", "concrete").index(rows[i]["label"]) for i in idx]
        assert not any(rows[i]["column_id"] == "1d_E" for i in idx)  # the starter_bars column is dropped


def test_part2_each_crop_is_predicted_by_its_group_model(site):
    make_part2(site)
    CT.part2("real", log=lambda *a: None)
    models = [CT.load_head2(os.path.join(site, "cmp", "models", f"cmp2_real_g{g}_seed0.pt")) for g in range(5)]
    for variant in TH.VARIANTS:
        rows = check_pred_format(os.path.join(site, "preds_cmp", variant, "cmp2_real_seed0.csv"), "cmp2_real",
                                 variant)
        _, X, *_ = TH._real_inputs(site, variant)
        differ = 0
        for i, (r, col) in enumerate(zip(rows, CROP_COLUMNS)):
            g = GROUPS.get(col, 0)  # a column without a group goes to group 0's model
            p = TH.predict_proba(models[g], X[i:i + 1])[0]
            assert r["p_starter_bars"] == "0"
            assert float(r["p_formwork"]) == pytest.approx(float(p[0]), abs=1e-6)
            assert float(r["p_concrete"]) == pytest.approx(float(p[1]), abs=1e-6)
            assert r["pred"] == ("formwork" if p[0] >= p[1] else "concrete")
            other = TH.predict_proba(models[(g + 1) % 5], X[i:i + 1])[0]
            differ += abs(float(other[0]) - float(p[0])) > 1e-6
        assert differ > 0  # the group models are different models
    assert not os.path.exists(os.path.join(site, "preds_cmp_restricted"))


def test_part2_records_hold_no_class_count_and_no_label_word(site, capsys):
    make_part2(site)
    CT.part2("real")
    out = capsys.readouterr()
    text = out.out + out.err
    for g in range(5):
        with open(os.path.join(site, "cmp", "models", f"cmp2_real_g{g}_seed0.json"), encoding="utf-8") as f:
            raw = f.read()
        text += raw
        rec = json.loads(raw)
        assert rec["hyperparameters"]["epochs"] == 20 and rec["hyperparameters"]["lr"] == 1e-3
        assert rec["hyperparameters"]["n_classes"] == 2 and rec["seed"] == 0 and rec["group"] == g
        assert rec["features"]["sha256"] == TH.sha256_file(os.path.join(site, "features", "cmp2_real.npz"))
        assert rec["list"]["sha256"] == TH.sha256_file(os.path.join(site, "cmp", "lists", "cmp2_real.csv"))
        assert rec["model"]["sha256"] == TH.sha256_file(os.path.join(site, "cmp", "models",
                                                                     f"cmp2_real_g{g}_seed0.pt"))
        assert rec["rows_outside_group_per_floor"] == {"Kat_1": 24, "Kat_2": 24}
        assert not any("count" in k or "weight" in k for k in rec if k != "hyperparameters")
    for word in LABEL_WORDS:
        assert word not in text
    assert "rows per group and floor" in text
    for variant in TH.VARIANTS:
        p = os.path.join(site, "preds_cmp", variant, "cmp2_real_seed0.csv")
        assert TH.sha256_file(p) in text


def test_part2_refuses_bad_inputs(site):
    rows = make_part2(site)
    lst = os.path.join(site, "cmp", "lists", "cmp2_real.csv")
    quiet = lambda *a: None  # noqa: E731
    bad = [dict(r) for r in rows]
    bad[0]["group"] = "3"  # the list's group differs from groups.json
    write_list(lst, bad)
    with pytest.raises(ValueError, match="group"):
        CT.part2("real", log=quiet)
    write_list(lst, rows)
    gj = os.path.join(site, "cmp", "lists", "groups.json")
    with open(gj, "w") as f:
        json.dump(dict(GROUPS, **{"2d_Z": 1}), f)  # a grouped column that has no course crop
    with pytest.raises(ValueError, match="column_id"):
        CT.part2("real", log=quiet)
    with open(gj, "w") as f:
        json.dump(dict(GROUPS, **{"1d_A": 7}), f)
    with pytest.raises(ValueError, match="group"):
        CT.part2("real", log=quiet)
    with open(gj, "w") as f:
        json.dump(GROUPS, f)
    bad = [dict(r) for r in rows]
    bad[5]["sha256"] = "0" * 64
    write_list(lst, bad)
    with pytest.raises(ValueError, match="sha256"):
        CT.part2("real", log=quiet)
    assert not os.path.exists(os.path.join(site, "preds_cmp"))


def test_fit2_same_seed_identical_weights_and_last_epoch():
    rng = np.random.default_rng(5)
    y = np.array([0, 1] * 100)
    X = np.concatenate([feat_of(rng, ("formwork", "concrete")[c], 1) for c in y])
    a, b, c = CT.fit2(X, y, 0), CT.fit2(X, y, 0), CT.fit2(X, y, 1)
    assert list(a) == list(b)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not all(torch.equal(a[k], c[k]) for k in a)
    assert a["net.3.weight"].shape == (2, 256) and a["net.0.weight"].shape == (256, 768)


def reference_fit2(X, y, seed, *, epochs=20, batch=128, lr=1e-3, weight_decay=1e-4, hidden=256, dropout=0.1,
                   weighted=True) -> dict:
    """D8's Part 2 settings written out with literal numbers (none read from cmp_train.HP2): MLP 768-256-2 with
    dropout 0.1, class-balanced cross entropy (w_c = N / (2 n_c)), AdamW lr 1e-3 and weight decay 1e-4, batch 128,
    20 epochs, the weights after the last epoch."""
    TH.set_determinism(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
    n = len(Xt)
    counts = np.bincount(y, minlength=2)
    w = torch.tensor([n / (2 * counts[0]), n / (2 * counts[1])], dtype=torch.float32)
    model = TH.MLPHead(768, hidden, 2, dropout)
    crit = torch.nn.CrossEntropyLoss(weight=w) if weighted else torch.nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for b in range(0, n, batch):
            idx = perm[b:b + batch]
            loss = crit(model(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _same_state(a: dict, b: dict) -> bool:
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_fit2_is_the_part2_training_of_the_protocol_bit_for_bit():
    """Pins what the loop of fit2 does (not what HP2 says): an unbalanced set of 300 rows, so three batches of
    128, 128 and 44 per epoch, compared bit for bit with the reference loop above."""
    rng = np.random.default_rng(7)
    y = np.array([0] * 230 + [1] * 70)
    rng.shuffle(y)
    X = np.concatenate([feat_of(rng, ("formwork", "concrete")[c], 1) for c in y])
    got = CT.fit2(X, y, 0)
    assert _same_state(got, reference_fit2(X, y, 0))
    assert _same_state(CT.fit2(X, y, 3), reference_fit2(X, y, 3))
    # the comparison is sensitive to each setting: one changed setting gives other weights
    for change in ({"epochs": 19}, {"epochs": 21}, {"epochs": 1}, {"batch": 127}, {"batch": 7}, {"batch": 300},
                   {"weight_decay": 0.0}, {"weight_decay": 1e-2}, {"lr": 2e-3}, {"hidden": 128}, {"dropout": 0.0},
                   {"weighted": False}):
        assert not _same_state(got, reference_fit2(X, y, 0, **change)), change
    assert {k: CT.HP2[k] for k in ("in_dim", "hidden", "n_classes", "dropout", "lr", "weight_decay", "batch_size",
                                   "epochs")} == {"in_dim": 768, "hidden": 256, "n_classes": 2, "dropout": 0.1,
                                                  "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "epochs": 20}


def test_class_weights2():
    w = CT.class_weights2(np.array([0, 0, 0, 1]))
    assert w.tolist() == pytest.approx(TH.class_weights(np.array([0, 0, 0, 1]), 2).tolist())  # N / (2 n_c)
    w = CT.class_weights2(np.array([1, 1, 1]))  # one class absent: weights over the classes present
    assert w.tolist() == [0.0, 1.0]
    rng = np.random.default_rng(6)
    state = CT.fit2(feat_of(rng, "concrete", 40), np.ones(40, dtype=np.int64), 0)
    assert all(bool(torch.isfinite(v).all()) for v in state.values())
    with pytest.raises(ValueError):
        CT.class_weights2(np.array([], dtype=np.int64))


# ---------------------------------------------------------------------------------------------------- freeze
def _touch(out: str, folder: str, variant: str, name: str) -> None:
    p = os.path.join(out, folder, variant, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(folder + variant + name)


def test_freeze_part1_format_and_no_overwrite(site):
    for folder in ("preds_cmp", "preds_cmp_restricted"):
        for variant in TH.VARIANTS:
            for m in ("cmp1_gercekci", "cmp1_kat1mixed"):
                _touch(site, folder, variant, f"{m}_seed0.csv")
    _touch(site, "preds_cmp", "noise", "cmp2_real_seed0.csv")          # not Part 1
    _touch(site, "preds_cmp", "noise", "cmp1_vlm3b_gercekci_seed0.csv")  # the VLM has its own list
    path = CT.freeze(1, log=lambda *a: None)
    assert path == os.path.join(site, "freeze", "cmp_part1_preds.sha256")
    lines = open(path, encoding="utf-8").read().splitlines()
    assert lines[0].startswith("# ") and len(lines) == 9
    for line in lines[1:]:
        hexd, rel = line.split(" *")
        assert "\\" not in rel and rel.startswith("work/out/cmp728/preds_cmp")
        assert "cmp2_" not in rel and "vlm" not in rel
        assert TH.sha256_file(os.path.join(CT.ROOT, rel)) == hexd and len(hexd) == 64
    before = open(path, "rb").read()
    with pytest.raises(RuntimeError, match="exists"):
        CT.freeze(1, log=lambda *a: None)
    assert open(path, "rb").read() == before


def test_freeze_refuses_a_missing_file_and_part2(site):
    for variant in TH.VARIANTS:
        for s in ("real", "twin", "mixed"):
            _touch(site, "preds_cmp", variant, f"cmp2_{s}_seed0.csv")
    os.remove(os.path.join(site, "preds_cmp", "zero", "cmp2_mixed_seed0.csv"))
    with pytest.raises(FileNotFoundError):
        CT.freeze(2, log=lambda *a: None)
    assert not glob.glob(os.path.join(site, "freeze", "*"))
    with pytest.raises(FileNotFoundError):
        CT.freeze(1, log=lambda *a: None)
    _touch(site, "preds_cmp", "zero", "cmp2_mixed_seed0.csv")
    path = CT.freeze(2, log=lambda *a: None)
    lines = open(path, encoding="utf-8").read().splitlines()
    assert os.path.basename(path) == "cmp_part2_preds.sha256" and len(lines) == 7
    assert all("/cmp2_" in x for x in lines[1:])


def test_cli_parses(site, capsys):
    make_part2(site)
    assert CT.main(["part2", "--source", "real"]) == 0
    assert os.path.isfile(os.path.join(site, "preds_cmp", "noise", "cmp2_real_seed0.csv"))
    with pytest.raises(SystemExit):
        CT.main(["part1", "--model", "plain"])
