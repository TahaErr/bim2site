"""test_cmp_train3.py -- tests of cmp_train3.py (protocol D126). Synthetic features and lists in temp folders only.

Run: KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 python -B -m pytest scripts/cmp728/test_cmp_train3.py -q
     -p no:cacheprovider
"""
from __future__ import annotations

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
import cmp_train2 as T2  # noqa: E402
import cmp_train3 as C3  # noqa: E402
from test_cmp_train import (CROP_COLUMNS, GROUPS, LABEL_WORDS, feat_of, make_part1, make_part2,  # noqa: E402,F401
                            read_csv, site)
from test_cmp_train2 import make_big  # noqa: E402

QUIET = lambda *a: None  # noqa: E731
TWO = ("formwork", "concrete")
D8 = dict(n_classes=2, lr=1e-3, epochs=20, dropout=0.1)
MODELS = ("cmp3_ft_k00", "cmp3_ft_k04", "cmp3_ft_k08", "cmp3_ft_k16", "cmp3_ft_k32", "cmp3_ft_kall")


def same(a: dict, b: dict) -> bool:
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def toy(n: int = 300, seed: int = 5):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(np.int64)  # unbalanced; 300 rows give batches of 128, 128 and 44
    return np.concatenate([feat_of(rng, TWO[c], 1) for c in y]), y


def spy_ft(monkeypatch) -> list:
    seen, real = [], C3.fit_ft

    def spy(X, y, seed, **kw):
        seen.append({"idx": X[:, 0].copy(), "y": np.asarray(y).copy(), "seed": seed, **kw})
        return real(X, y, seed, **kw)

    monkeypatch.setattr(C3, "fit_ft", spy)
    return seen


# ---------------------------------------------------------------------------------------------------- trainer
def test_registered_settings():
    assert C3.PRE == dict(n_classes=2, lr=1e-3, epochs=20, dropout=0.1)
    assert C3.FT == dict(n_classes=2, lr=3e-4, epochs=20, dropout=0.1)
    assert (CT.HP2["batch_size"], CT.HP2["weight_decay"], CT.HP2["hidden"]) == (128, 1e-4, 256)
    assert C3.SEEDS == (0, 1, 2) and C3.KS == (4, 8, 16, 32, "all") and C3.MODELS == MODELS


@pytest.mark.parametrize("seed", [0, 2])
def test_fit_ft_equals_fitn_bit_for_bit_from_fitns_own_init(seed):
    X, y = toy()
    want = T2.fitn(X, y, seed, **D8)
    init = C3.fitn_init(seed, X.shape[1], 2, 0.1)
    kept = {k: v.clone() for k, v in init.items()}
    assert same(C3.fit_ft(X, y, seed, init_state=init, **D8), want)
    assert same(init, kept)  # the init state is not trained in place
    assert same(C3.fit_ft(X, y, seed, **D8), want)  # no init_state: fitn itself
    assert same(want, CT.fit2(X, y, seed))  # and D8's settings are fit2's
    other = C3.fitn_init(seed + 1, X.shape[1], 2, 0.1)
    assert not same(other, init) and not same(C3.fit_ft(X, y, seed, init_state=other, **D8), want)
    assert not same(C3.fit_ft(X, y, seed, init_state=init, **dict(D8, lr=3e-4)), want)


def test_fit_ft_with_lr_0_returns_the_init_weights():
    X, y = toy(200)
    init = T2.fitn(X, y, 1, **dict(D8, epochs=2))  # some trained weights, not an initialisation
    out = C3.fit_ft(X, y, 0, init_state=init, n_classes=2, lr=0.0, epochs=3, dropout=0.1)
    assert same(out, init) and all(out[k] is not init[k] for k in out)


def test_fit_ft_moves_from_the_init_and_is_repeatable():
    X, y = toy(200)
    init = T2.fitn(X, y, 1, **dict(D8, epochs=2))
    a = C3.fit_ft(X, y, 0, init_state=init, **C3.FT)
    assert same(a, C3.fit_ft(X, y, 0, init_state=init, **C3.FT)) and not same(a, init)
    assert not same(a, C3.fit_ft(X, y, 1, init_state=init, **C3.FT))  # the data order and dropout follow the seed


# --------------------------------------------------------------------------------------------------------- ft
def test_ft_trains_on_the_curves_draw_of_every_seed_group_and_k(site, monkeypatch):
    """The real rows of every (seed, group, k) are the rows cmp_train2.curve gave to fit2 for cmp3_real."""
    rows, groups, label = make_big(site, monkeypatch)
    sim = make_part1(site, "cmp1_gercekci")
    sds = (1, 2)
    curve = {}
    with monkeypatch.context() as mp:
        seen, real = [], CT.fit2
        mp.setattr(CT, "fit2", lambda X, y, seed=0: (seen.append((X[:, 0].copy(), np.asarray(y).copy(), seed)),
                                                     real(X, y, seed))[1])
        T2.curve(seeds=sds, log=QUIET)
        it = iter(seen)
        for k in T2.KS:  # curve's order: k, seed, condition (real, then simreal), group
            for s in sds:
                for g in range(5):
                    idx, y, seed = next(it)
                    assert seed == s
                    curve[s, g, k] = (idx.astype(int).tolist(), y.tolist())
                for g in range(5):
                    next(it)
    calls = spy_ft(monkeypatch)
    out = C3.ft(seeds=sds, log=QUIET)
    assert len(calls) == len(sds) * (1 + 5 * 5)
    sim_y = [TWO.index(r["label"]) for r in sim if r["split"] == "train" and r["label"] in TWO]
    it = iter(calls)
    for s in sds:  # ft's order: seed, the pretraining, then k, group
        pre = next(it)
        assert pre["seed"] == s and pre["y"].tolist() == sim_y and pre.get("init_state") is None
        assert {k: pre[k] for k in C3.PRE} == C3.PRE
        pre_state = CT.load_head2(os.path.join(site, "cmp", "r3", f"cmp3_ft_k00_seed{s}.pt")).state_dict()
        assert same(dict(pre_state), T2.fitn(sim_feats(site, sim), np.array(sim_y), s, **D8))
        for k in C3.KS:
            for g in range(5):
                c = next(it)
                assert c["seed"] == s and {x: c[x] for x in C3.FT} == C3.FT
                assert (c["idx"].astype(int).tolist(), c["y"].tolist()) == curve[s, g, k], (s, g, k)
                assert same(c["init_state"], dict(pre_state))  # every group starts from the seed's pretraining
                cols = {rows[i]["column_id"] for i in c["idx"].astype(int)}
                assert all(groups[col] != g and label[col] in TWO for col in cols)
                assert k == "all" or len(cols) == k
    assert out["curve_check"] and set(out["curve_check"].values()) == {True}  # the curve's models were there
    assert len(out["curve_check"]) == len(sds) * 25


def sim_feats(out: str, sim: list[dict]) -> np.ndarray:
    S = T2.load1("cmp1_gercekci")
    keep = [i for i, r in enumerate(sim) if r["split"] == "train" and r["label"] in TWO]
    return S["X"][keep]


def test_ft_refuses_a_draw_that_is_not_the_curves(site, monkeypatch):
    make_big(site, monkeypatch)
    make_part1(site, "cmp1_gercekci")
    T2.curve(seeds=(1,), ks=(8,), log=QUIET)
    real = T2.draw_columns
    monkeypatch.setattr(T2, "draw_columns", lambda F, C, k, seed, g: real(F, C, k, seed + 1, g))
    with pytest.raises(RuntimeError, match="curve"):
        C3.ft(seeds=(1,), ks=(8,), log=QUIET)
    assert not os.path.exists(os.path.join(site, "preds_cmp", "noise", "cmp3_ft_k08_seed1.csv"))


def test_ft_file_names_and_out_of_fold_mapping(site, capsys):
    make_part2(site, "real")
    make_part1(site, "cmp1_gercekci")
    out = C3.ft(seeds=(0,), ks=(4, "all"))
    printed = capsys.readouterr()
    assert not any(w in printed.out + printed.err for w in LABEL_WORDS)
    assert set(out["curve_check"].values()) == {None}  # no curve model in this root: nothing to compare with
    r3 = os.path.join(site, "cmp", "r3")
    names = ["cmp3_ft_k00_seed0"] + [f"cmp3_ft_{k}_g{g}_seed0" for k in ("k04", "kall") for g in range(5)]
    assert sorted(os.listdir(r3)) == sorted(f"{n}.{e}" for n in names for e in ("pt", "json"))
    for variant in TH.VARIANTS:
        folder = os.path.join(site, "preds_cmp", variant)
        assert sorted(os.listdir(folder)) == [f"cmp3_ft_{k}_seed0.csv" for k in ("k00", "k04", "kall")]
        crop_ids, X = CT.real_crops(variant, T2.load2("real")["extractor"], "test")
        assert crop_ids == [f"{variant}_{c}_tour0" for c in CROP_COLUMNS]
        pre = CT.load_head2(os.path.join(r3, "cmp3_ft_k00_seed0.pt"))
        rows = read_csv(os.path.join(folder, "cmp3_ft_k00_seed0.csv"))
        assert [r["crop_id"] for r in rows] == crop_ids and {r["model"] for r in rows} == {"cmp3_ft_k00"}
        p = TH.predict_proba(pre, X)
        for r, q in zip(rows, p):  # k00: every crop by the pretrained head, with no real data
            assert r["p_starter_bars"] == "0" and r["pred"] == TWO[int(q.argmax())]
            assert float(r["p_formwork"]) == pytest.approx(float(q[0]), abs=1e-6)
        for k in ("k04", "kall"):
            heads = [CT.load_head2(os.path.join(r3, f"cmp3_ft_{k}_g{g}_seed0.pt")) for g in range(5)]
            rows = read_csv(os.path.join(folder, f"cmp3_ft_{k}_seed0.csv"))
            assert [r["crop_id"] for r in rows] == crop_ids and {r["seed"] for r in rows} == {"0"}
            assert {r["model"] for r in rows} == {f"cmp3_ft_{k}"}
            differs = 0
            for i, (r, col) in enumerate(zip(rows, CROP_COLUMNS)):
                g = GROUPS.get(col, 0)  # a column without a group: group 0's model
                q = TH.predict_proba(heads[g], X[i:i + 1])[0]
                assert r["p_starter_bars"] == "0"
                assert float(r["p_formwork"]) == pytest.approx(float(q[0]), abs=1e-6)
                assert float(r["p_concrete"]) == pytest.approx(float(q[1]), abs=1e-6)
                o = TH.predict_proba(heads[(g + 1) % 5], X[i:i + 1])[0]
                differs += abs(float(o[0]) - float(q[0])) > 1e-6
            assert differs  # the group models are not one model
    assert not os.path.exists(os.path.join(site, "preds_cmp_restricted"))
    assert not os.path.exists(os.path.join(site, "cmp", "models"))


def test_ft_records_hold_rows_per_floor_and_group_and_no_label_word(site):
    rows = make_part2(site, "real")
    make_part1(site, "cmp1_gercekci")
    C3.ft(seeds=(0,), ks=(4, "all"), log=QUIET)
    r3 = os.path.join(site, "cmp", "r3")
    for name in sorted(os.listdir(r3)):
        if not name.endswith(".json"):
            continue
        with open(os.path.join(r3, name), encoding="utf-8") as f:
            text = f.read()
        assert not any(w in text for w in LABEL_WORDS), name
        rec = json.loads(text)
        pt = os.path.join(r3, name[:-5] + ".pt")
        assert rec["model"]["sha256"] == TH.sha256_file(pt) and rec["seed"] == 0
    rec = json.load(open(os.path.join(r3, "cmp3_ft_kall_g2_seed0.json"), encoding="utf-8"))
    assert rec["group"] == 2 and rec["k"] == "all" and rec["hyperparameters"]["lr"] == 3e-4
    assert rec["init"]["sha256"] == TH.sha256_file(os.path.join(r3, "cmp3_ft_k00_seed0.pt"))
    want = {fl: {str(g): sum(r["floor"] == fl and int(r["group"]) == g for r in rows) if g != 2 else 0
                 for g in range(5)} for fl in CT.FLOOR_CODE}
    assert rec["rows_per_floor_and_group"] == want  # counted before the two-class filter
    pre = json.load(open(os.path.join(r3, "cmp3_ft_k00_seed0.json"), encoding="utf-8"))
    assert pre["hyperparameters"]["lr"] == 1e-3 and "rows_per_floor_and_group" not in pre


def test_ft_is_repeatable_and_refuses_other_bytes(site):
    make_part2(site, "real")
    make_part1(site, "cmp1_gercekci")
    a = C3.ft(seeds=(1,), ks=(4,), log=QUIET)
    assert C3.ft(seeds=(1,), ks=(4,), log=QUIET)["files"] == a["files"]  # the same bytes: no refusal
    p = os.path.join(site, "preds_cmp", "zero", "cmp3_ft_k04_seed1.csv")
    with open(p, "ab") as f:
        f.write(b"x\n")
    with pytest.raises(RuntimeError, match="exists with other predictions"):
        C3.ft(seeds=(1,), ks=(4,), log=QUIET)


def test_out_root_keeps_the_input_root_clean(site, tmp_path_factory):
    make_part2(site, "real")
    make_part1(site, "cmp1_gercekci")
    other = str(tmp_path_factory.mktemp("other"))
    assert C3.main(["ft", "--out-root", other, "--seeds", "2", "--ks", "4"]) == 0
    assert os.path.isfile(os.path.join(other, "preds_cmp", "noise", "cmp3_ft_k04_seed2.csv"))
    assert os.path.isfile(os.path.join(other, "preds_cmp", "zero", "cmp3_ft_k00_seed2.csv"))
    assert not os.path.exists(os.path.join(site, "preds_cmp")) and not os.path.exists(os.path.join(site, "cmp", "r3"))


# ----------------------------------------------------------------------------------------------------- freeze
def _touch(out: str, variant: str, name: str) -> None:
    p = os.path.join(out, "preds_cmp", variant, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(name)


def test_freeze_lists_the_36_files_once(site):
    for variant in TH.VARIANTS:
        for m in MODELS:
            for s in (0, 1, 2):
                _touch(site, variant, f"{m}_seed{s}.csv")
        _touch(site, variant, "cmp3_real_k04_seed0.csv")  # another model's file is not listed
    last = os.path.join(site, "preds_cmp", "zero", "cmp3_ft_kall_seed2.csv")
    os.rename(last, last + ".away")
    with pytest.raises(FileNotFoundError, match="cmp3_ft_kall_seed2"):
        C3.freeze(log=QUIET)
    assert not os.path.exists(os.path.join(site, "freeze", "cmp_r3_ft.sha256"))
    os.rename(last + ".away", last)
    path = C3.freeze(log=QUIET)
    assert path == os.path.join(site, "freeze", "cmp_r3_ft.sha256")
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0].startswith("#") and len(lines) == 37
    want = sorted(f"work/out/cmp728/preds_cmp/{v}/{m}_seed{s}.csv" for v in TH.VARIANTS for m in MODELS
                  for s in (0, 1, 2))
    assert [ln.split(" *", 1)[1] for ln in lines[1:]] == want
    for ln in lines[1:]:
        digest, rel = ln.split(" *", 1)
        assert digest == TH.sha256_file(os.path.join(CT.ROOT, rel))
    with pytest.raises(RuntimeError, match="never rewritten"):
        C3.freeze(log=QUIET)
    with pytest.raises(RuntimeError, match="frozen"):
        C3.ft(seeds=(0,), ks=(4,), log=QUIET)  # nothing is trained after the freeze
