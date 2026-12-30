"""test_cmp_train2.py -- tests of cmp_train2.py (protocol D124). Synthetic features and lists in temp folders only.

Run: KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8 python -B -m pytest scripts/cmp728/test_cmp_train2.py -q
     -p no:cacheprovider
"""
from __future__ import annotations

import glob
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
import test_cmp_train as T1  # noqa: E402
from test_cmp_train import (CROP_COLUMNS, GROUPS, LABEL_WORDS, make_part1, make_part2, read_csv,  # noqa: E402,F401
                            site)

QUIET = lambda *a: None  # noqa: E731
TWO = ("formwork", "concrete")


def make_all(out: str) -> dict:
    rows = {m: make_part1(out, m) for m in CT.PART1_MODELS}
    for s in CT.SOURCES:
        rows[s] = make_part2(out, s)
    return rows


def pred(out: str, folder: str, variant: str, name: str) -> str:
    return os.path.join(out, folder, variant, name + ".csv")


def body(path: str, model: str) -> list[list[str]]:
    """The rows of a prediction file without the model column, after checking that column."""
    rows = read_csv(path)
    assert {r["model"] for r in rows} == {model}
    return [[v for k, v in r.items() if k != "model"] for r in rows]


def spy_fit2(monkeypatch) -> list:
    seen, real = [], CT.fit2

    def spy(X, y, seed=0):
        seen.append((X[:, 0].copy(), np.asarray(y).copy(), seed))
        return real(X, y, seed)

    monkeypatch.setattr(CT, "fit2", spy)
    return seen


def make_big(out: str, monkeypatch) -> tuple[list[dict], dict, dict]:
    """A larger synthetic site than test_cmp_train's: 50 columns with 2 views each, so that every k below 'all'
    draws. Rewrites the crop manifest, the crop features, cmp2_real's list and features and groups.json.
    Returns (list rows, {column: group}, {column: label})."""
    cols = sorted(f"{fl}_{i:02d}" for fl in ("1d", "2d") for i in range(25))
    order = np.random.default_rng(11).permutation(len(cols))
    groups = {c: int(order[j] % 5) for j, c in enumerate(cols)}
    label = {c: "starter_bars" if order[j] % 10 == 9 else "formwork" if order[j] % 10 in (0, 3, 6) else "concrete"
             for j, c in enumerate(cols)}
    monkeypatch.setattr(CT, "N_CROPS", len(cols))
    rng = np.random.default_rng(12)
    man = []
    for variant in TH.VARIANTS:
        ids = [f"{variant}_{c}_tour0" for c in cols]
        shas = [T1.sha_bytes(i.encode()) for i in ids]
        man += [{"crop_id": i, "variant": variant, "floor": "Kat_1" if c.startswith("1d") else "Kat_2",
                 "column_id": c, "sha256": h} for i, c, h in zip(ids, cols, shas)]
        T1.write_npz(os.path.join(out, "features", f"real_{variant}.npz"), ids, T1.feat_of(rng, None, len(cols)),
                     shas, f"real_{variant}")
    with open(os.path.join(out, "real", "crops_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        f.write(",".join(man[0]) + "\n" + "".join(",".join(r.values()) + "\n" for r in man))
    rows, feats = [], []
    for c in cols:
        for v in range(2):
            sid = f"real_{c}_t{v}"
            rows.append({"sample_id": sid, "path": f"C:/x/{sid}.jpg", "sha256": T1.sha_bytes(sid.encode()),
                         "source": "real", "floor": "Kat_1" if c.startswith("1d") else "Kat_2", "column_id": c,
                         "view_item": f"{c}_t{v}", "group": str(groups[c]), "label": label[c]})
            feats.append(T1.feat_of(rng, label[c], 1))
    X = np.concatenate(feats)
    X[:, 0] = np.arange(len(rows))  # the marker of test_cmp_train: feature 0 is the row's index in the list
    lists = os.path.join(out, "cmp", "lists")
    T1.write_list(os.path.join(lists, "cmp2_real.csv"), rows)
    paths_list = os.path.join(lists, "cmp2_real_paths.csv")
    T1.write_list(paths_list, [dict(r, group="", label="") for r in rows])
    T1.write_npz(os.path.join(out, "features", "cmp2_real.npz"), [r["sample_id"] for r in rows], X,
                 [r["sha256"] for r in rows], "cmp2_real", paths_list)
    with open(os.path.join(lists, "groups.json"), "w", encoding="utf-8") as f:
        json.dump(groups, f)
    return rows, groups, label


# ------------------------------------------------------------------------------------------------------ seeds
def test_seeds_writes_seeded_names_only(site, monkeypatch):
    make_all(site)
    seen = spy_fit2(monkeypatch)
    calls, real_train = [], TH.train

    def spy(arm, seed, **kw):
        calls.append((arm, seed, os.path.abspath(kw["out_root"]), kw["summary"]))
        return real_train(arm, seed, **kw)

    monkeypatch.setattr(TH, "train", spy)
    T2.seeds(1, log=QUIET)
    cmp_root = os.path.abspath(os.path.join(site, "cmp"))
    assert calls == [("cmp1_gercekci", 1, cmp_root, False), ("cmp1_kat1mixed", 1, cmp_root, False)]
    assert len(seen) == 15 and {s for *_, s in seen} == {1}
    names = sorted(os.listdir(os.path.join(site, "cmp", "models")))
    assert names == sorted([f"{m}_seed1.{e}" for m in CT.PART1_MODELS for e in ("pt", "json")]
                           + [f"cmp2_{s}_g{g}_seed1.{e}" for s in CT.SOURCES for g in range(5) for e in ("pt", "json")])
    for variant in TH.VARIANTS:
        assert sorted(os.listdir(os.path.join(site, "preds_cmp", variant))) == sorted(
            [f"{m}_seed1.csv" for m in CT.PART1_MODELS] + [f"cmp2_{s}_seed1.csv" for s in CT.SOURCES])
        assert sorted(os.listdir(os.path.join(site, "preds_cmp_restricted", variant))) == sorted(
            f"{m}_seed1.csv" for m in CT.PART1_MODELS)
        rows = read_csv(pred(site, "preds_cmp", variant, "cmp2_twin_seed1"))
        assert [r["crop_id"] for r in rows] == [f"{variant}_{c}_tour0" for c in CROP_COLUMNS]
        assert {r["seed"] for r in rows} == {"1"} and {r["model"] for r in rows} == {"cmp2_twin"}
        res = read_csv(pred(site, "preds_cmp_restricted", variant, "cmp1_gercekci_seed1"))
        assert {r["p_starter_bars"] for r in res} == {"0"} and {r["seed"] for r in res} == {"1"}
    assert not glob.glob(os.path.join(site, "**", "*_seed0*"), recursive=True)
    rec = json.load(open(os.path.join(site, "cmp", "models", "cmp2_real_g3_seed1.json"), encoding="utf-8"))
    assert rec["seed"] == 1 and rec["group"] == 3 and rec["hyperparameters"] == json.loads(json.dumps(CT.HP2))


def test_seed0_reproduces_round1_byte_for_byte(site, tmp_path_factory):
    for m in CT.PART1_MODELS:  # round 1, in its order: Part 1 before the gate file of Part 2 exists
        make_part1(site, m)
        CT.part1(m, log=QUIET)
    for s in CT.SOURCES:
        make_part2(site, s)
        CT.part2(s, log=QUIET)
    with pytest.raises(RuntimeError, match="seed 0"):
        T2.seeds(0, log=QUIET)  # never into the root that holds round 1
    other = str(tmp_path_factory.mktemp("check"))
    T2.seeds(0, out_root=other, log=QUIET)
    files = [os.path.relpath(p, site) for p in glob.glob(os.path.join(site, "preds_cmp*", "*", "*.csv"))]
    assert len(files) == 2 * (5 + 2)
    for rel in files:
        with open(os.path.join(site, rel), "rb") as a, open(os.path.join(other, rel), "rb") as b:
            assert a.read() == b.read(), rel
    for s in CT.SOURCES:
        for g in range(5):
            rel = os.path.join("cmp", "models", f"cmp2_{s}_g{g}_seed0.pt")
            assert TH.sha256_file(os.path.join(site, rel)) == TH.sha256_file(os.path.join(other, rel))


def test_seeds_refuses_after_its_freeze_and_other_bytes(site):
    make_all(site)
    T2.seeds(2, log=QUIET)
    p = pred(site, "preds_cmp", "noise", "cmp2_real_seed2")
    with open(p, "ab") as f:
        f.write(b"x\n")
    with pytest.raises(RuntimeError, match="exists with other predictions"):
        T2.seeds(2, log=QUIET)
    os.makedirs(os.path.join(site, "freeze"), exist_ok=True)
    open(os.path.join(site, "freeze", "cmp_r2_seeds.sha256"), "w").close()
    with pytest.raises(RuntimeError, match="frozen"):
        T2.seeds(1, log=QUIET)


# --------------------------------------------------------------------------------------------------- realtwin
def test_realtwin_trains_on_the_rows_of_both_sources(site, monkeypatch):
    rows = make_part2(site, "real")
    make_part2(site, "twin")
    seen = spy_fit2(monkeypatch)
    T2.realtwin(seeds=(0, 2), log=QUIET)
    assert [s for *_, s in seen] == [0] * 5 + [2] * 5
    for g, (idx, y, _) in enumerate(seen[:5]):
        want = [i for i, r in enumerate(rows) if int(r["group"]) != g and r["label"] in TWO]
        assert idx.astype(int).tolist() == want + want  # the real rows, then the twin rows of the same views
        assert y.tolist() == [TWO.index(rows[i]["label"]) for i in want] * 2
    for variant in TH.VARIANTS:
        for s in (0, 2):
            r = read_csv(pred(site, "preds_cmp", variant, f"cmp2_realtwin_seed{s}"))
            assert len(r) == len(CROP_COLUMNS) and {x["seed"] for x in r} == {str(s)}
            assert {x["model"] for x in r} == {"cmp2_realtwin"} and {x["p_starter_bars"] for x in r} == {"0"}
    assert os.path.isfile(os.path.join(site, "cmp", "models", "cmp2_realtwin_g4_seed2.pt"))
    assert not os.path.exists(os.path.join(site, "preds_cmp_restricted"))


# ------------------------------------------------------------------------------------------------------ curve
def test_draw_columns_is_stratified_and_deterministic():
    F = [f"f{i:02d}" for i in range(10)]
    C = [f"c{i:02d}" for i in range(30)]
    for k in (4, 8, 16, 32):
        d = T2.draw_columns(F[::-1], C[::-1], k, 1, 2)
        assert d == T2.draw_columns(F, C, k, 1, 2) and d == sorted(d) and len(set(d)) == k  # order-free, repeatable
        assert sum(c in F for c in d) == round(k * 0.25)
    assert T2.draw_columns(F, C, 8, 1, 2) != T2.draw_columns(F, C, 8, 2, 2)
    assert T2.draw_columns(F, C, 8, 1, 2) != T2.draw_columns(F, C, 8, 1, 3)
    assert T2.draw_columns(F, C, "all", 0, 0) == sorted(F + C)
    one = T2.draw_columns(F[:1], [f"c{i:02d}" for i in range(99)], 4, 0, 0)
    assert sum(c in F for c in one) == 1 and len(one) == 4  # at least one when the pool has any
    assert T2.draw_columns([], C, 4, 0, 0) == sorted(T2.draw_columns([], C, 4, 0, 0)) and len(
        T2.draw_columns([], C, 4, 0, 0)) == 4
    assert T2.draw_columns(F, C, 99, 0, 0) == sorted(F + C)  # a pool smaller than k is taken whole
    # the registered generator: default_rng([seed, g, k]) over the sorted ids, formwork first
    rng = np.random.default_rng([1, 2, 8])
    f = rng.choice(np.array(F), 2, replace=False).tolist()
    c = rng.choice(np.array(C), 6, replace=False).tolist()
    assert T2.draw_columns(F, C, 8, 1, 2) == sorted(f + c)


def test_curve_rows_names_and_kall_equals_real(site, monkeypatch):
    rows = make_part2(site, "real")
    sim = make_part1(site, "cmp1_gercekci")
    n_sim = sum(r["split"] == "train" and r["label"] in TWO for r in sim)
    CT.part2("real", log=QUIET)  # round 1's cmp2_real seed 0
    seen = spy_fit2(monkeypatch)
    out = T2.curve(seeds=(0,), log=QUIET)
    assert len(seen) == 2 * 5 * 5
    col_of = [r["column_id"] for r in rows]
    it = iter(seen)
    for k in T2.KS:  # order: k, seed, condition, group
        real_sets = []
        for g in range(5):
            idx, y, s = next(it)
            idx = idx.astype(int).tolist()
            cols = {col_of[i] for i in idx}
            assert s == 0 and all(GROUPS[c] != g for c in cols)
            assert all(rows[i]["label"] in TWO for i in idx)
            assert idx == [i for i in range(len(rows)) if col_of[i] in cols]  # every view of a drawn column
            if k == "all":
                assert idx == [i for i, r in enumerate(rows) if int(r["group"]) != g and r["label"] in TWO]
            else:
                assert len(cols) <= k
            real_sets.append((idx, y.tolist()))
        for g in range(5):
            idx, y, s = next(it)
            n = len(real_sets[g][0])
            assert idx[:n].astype(int).tolist() == real_sets[g][0] and len(idx) == n + n_sim
            assert y[:n].tolist() == real_sets[g][1]
            want = [TWO.index(r["label"]) for r in sim if r["split"] == "train" and r["label"] in TWO]
            assert y[n:].tolist() == want
    names = [f"cmp3_{c}_k{k}" for c in ("real", "simreal") for k in ("04", "08", "16", "32", "all")]
    for variant in TH.VARIANTS:
        got = sorted(os.listdir(os.path.join(site, "preds_cmp", variant)))
        assert got == sorted([f"{n}_seed0.csv" for n in names] + ["cmp2_real_seed0.csv"])
        assert body(pred(site, "preds_cmp", variant, "cmp3_real_kall_seed0"), "cmp3_real_kall") == body(
            pred(site, "preds_cmp", variant, "cmp2_real_seed0"), "cmp2_real")
        assert body(pred(site, "preds_cmp", variant, "cmp3_simreal_kall_seed0"), "cmp3_simreal_kall") != body(
            pred(site, "preds_cmp", variant, "cmp2_real_seed0"), "cmp2_real")
    assert out["kall_equals_cmp2_real"] == {"0": True}
    again = T2.curve(seeds=(0,), log=QUIET)  # deterministic: the same bytes, so no refusal
    assert again["files"] == out["files"]


def test_curve_trains_on_the_registered_draw_of_each_k_seed_and_group(site, monkeypatch):
    """curve's own call of the draw: the pool is all four other groups, formwork is the first class, and the
    generator is default_rng([seed, g, k]). The expectation is recomputed here without draw_columns."""
    rows, groups, label = make_big(site, monkeypatch)
    make_part1(site, "cmp1_gercekci")
    seen = spy_fit2(monkeypatch)
    ks, sds = (4, 8, 16, 32), (1, 2)
    T2.curve(seeds=sds, ks=ks, log=QUIET)
    assert len(seen) == len(ks) * len(sds) * 2 * 5
    col_of = [r["column_id"] for r in rows]
    it = iter(seen)
    draws = {}
    for k in ks:  # order: k, seed, condition, group
        for s in sds:
            real_idx = []
            for g in range(5):
                F = sorted(c for c in groups if groups[c] != g and label[c] == "formwork")
                C = sorted(c for c in groups if groups[c] != g and label[c] == "concrete")
                n_f = max(1, round(k * len(F) / (len(F) + len(C))))
                assert len(F) + len(C) > k and n_f <= len(F) and k - n_f <= len(C)  # a real draw, nothing clipped
                rng = np.random.default_rng([s, g, k])
                want = set(rng.choice(np.array(F), n_f, replace=False).tolist())
                want |= set(rng.choice(np.array(C), k - n_f, replace=False).tolist())
                assert len(want) == k
                idx, y, seed = next(it)
                idx = idx.astype(int).tolist()
                assert seed == s and {col_of[i] for i in idx} == want, (k, s, g)
                assert idx == [i for i in range(len(rows)) if col_of[i] in want]  # every view, in list order
                assert y.tolist() == [TWO.index(rows[i]["label"]) for i in idx]
                draws[k, s, g] = frozenset(want)
                real_idx.append(idx)
            for g in range(5):  # simreal: the same real rows first
                idx, _, seed = next(it)
                assert seed == s and idx[:len(real_idx[g])].astype(int).tolist() == real_idx[g]
                assert len(idx) > len(real_idx[g])
    assert all(draws[k, 1, g] != draws[k, 2, g] for k in ks for g in range(5))  # the seed changes the draw


def test_curve_log_does_not_depend_on_the_labels(site, monkeypatch):
    """No logged number may follow from a label (so no count by label can be derived): relabelling a column
    from the third class to one of the two classes changes only the hash lines of the prediction files."""
    def lines_of(out_root):
        got = []
        T2.curve(out_root=out_root, seeds=(0,), ks=(4, "all"), log=got.append)
        keep = [ln for ln in got if not (ln.startswith("[r2] ") and " *" in ln)]
        assert len(keep) < len(got) and any("rows per group and floor" in ln for ln in keep)
        return keep

    make_part1(site, "cmp1_gercekci")
    make_part2(site, "real")
    first = lines_of(None)
    assert T1.COL_LABEL["1d_E"] not in TWO
    monkeypatch.setitem(T1.COL_LABEL, "1d_E", "concrete")
    make_part2(site, "real")
    assert lines_of(os.path.join(site, "alt")) == first


def test_curve_refuses_when_kall_differs_from_cmp2_real(site):
    make_part2(site, "real")
    make_part1(site, "cmp1_gercekci")
    CT.part2("real", log=QUIET)
    for variant in TH.VARIANTS:
        p = pred(site, "preds_cmp", variant, "cmp2_real_seed0")
        with open(p, "rb") as f:
            raw = f.read()
        with open(p, "wb") as f:
            f.write(raw.replace(b"formwork,0,", b"concrete,0,", 1).replace(b",0,0.", b",0,0.9", 1))
    with pytest.raises(RuntimeError, match="kall"):
        T2.curve(seeds=(0,), ks=("all",), log=QUIET)


# ----------------------------------------------------------------------------------------------------- search
def test_grid_order_and_tie_rule():
    assert len(T2.GRID) == 18
    assert T2.GRID[:4] == [(3e-4, 10, 0.1), (3e-4, 10, 0.3), (3e-4, 20, 0.1), (3e-4, 20, 0.3)]
    assert T2.GRID[6] == (1e-3, 10, 0.1) and T2.GRID[-1] == (3e-3, 40, 0.3)
    assert T2.GRID.index((1e-3, 20, 0.1)) == 8
    assert T2.choose([0.5, 0.7, 0.7, 0.1]) == 1
    assert T2.choose([0.2] * 18) == 0
    assert T2.choose([0.1, 0.2, 0.9]) == 2


def test_fitn_equals_fit2_for_the_registered_setting():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 768)).astype(np.float32)
    y = (rng.random(300) < 0.3).astype(np.int64)
    for seed in (0, 1):
        a = CT.fit2(X, y, seed)
        b = T2.fitn(X, y, seed, n_classes=2, lr=1e-3, epochs=20, dropout=0.1)
        assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    a = CT.fit2(X, y, 0)
    for lr, ep, do in ((3e-3, 20, 0.1), (1e-3, 10, 0.1), (1e-3, 20, 0.3)):
        b = T2.fitn(X, y, 0, n_classes=2, lr=lr, epochs=ep, dropout=do)
        assert not all(torch.equal(a[k], b[k]) for k in a)
    one = np.ones(300, dtype=np.int64)  # one class present: the weights are over the classes present
    a, b = CT.fit2(X, one, 0), T2.fitn(X, one, 0, n_classes=2, lr=1e-3, epochs=20, dropout=0.1)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_fitn_three_classes_matches_train_head_fit():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(200, 768)).astype(np.float32)
    y = rng.integers(0, 3, 200)
    Xv = rng.normal(size=(50, 768)).astype(np.float32)
    yv = rng.integers(0, 3, 50)
    ref = TH.fit(X, y, Xv, yv, 0, epochs=3, log=QUIET)
    for e in (1, 2, 3):
        st = T2.fitn(X, y, 0, n_classes=3, lr=1e-3, epochs=e, dropout=0.1)
        f1 = TH.macro_f1(yv, TH.predict_proba(T2.head_of(st, 0.1), Xv).argmax(1))[0]
        assert f1 == ref["curve"][e - 1]["val_macro_f1"]
        if e == ref["best_epoch"]:  # train_head.fit keeps its best epoch; the same epoch has the same weights
            assert all(torch.equal(st[k], ref["state_dict"][k]) for k in st)
    one = TH.fit(X, y, Xv, yv, 0, epochs=1, log=QUIET)  # with one epoch, best = last
    st = T2.fitn(X, y, 0, n_classes=3, lr=1e-3, epochs=1, dropout=0.1)
    assert all(torch.equal(st[k], one["state_dict"][k]) for k in st)


def test_f1_present_is_over_the_classes_present():
    assert T2.f1_present([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0
    assert T2.f1_present([1, 1, 1, 1], [1, 1, 1, 0]) == pytest.approx(6 / 7)  # only class 1 is present
    assert T2.f1_present([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx((2 / 3 + 4 / 5) / 2)
    with pytest.raises(ValueError):
        T2.f1_present([], [])


def test_search2_nested_split_and_final_models(site, monkeypatch):
    rows = make_part2(site, "real")
    group = np.array([int(r["group"]) for r in rows])
    two = np.array([r["label"] in TWO for r in rows])
    for g in range(5):
        tr, va = T2.nested_masks(group, two, g)
        v = (g + 1) % 5
        assert not (tr & va).any() and not tr[group == g].any() and not va[group == g].any()
        assert not tr[group == v].any() and set(group[va]) <= {v} and set(group[tr]) == set(range(5)) - {g, v}
        assert (va == ((group == v) & two)).all() and (tr == ((group != g) & (group != v) & two)).all()
    seen, real = [], T2.fitn

    def spy(X, y, seed, **kw):
        seen.append((X[:, 0].astype(int).tolist(), seed, (kw["lr"], kw["epochs"], kw["dropout"]), kw["n_classes"]))
        return real(X, y, seed, **kw)

    monkeypatch.setattr(T2, "fitn", spy)
    scored = []
    real_f1 = T2.f1_present

    def f1_spy(y, p):
        scored.append(len(y))
        return real_f1(y, p)

    monkeypatch.setattr(T2, "f1_present", f1_spy)
    T2.search2("real", seeds=(0, 1), log=QUIET)
    n_search = 18 * 5
    assert len(seen) == n_search + 2 * 5 and {c for *_, c in seen} == {2}
    for j, (idx, seed, hp, _) in enumerate(seen[:n_search]):  # order: setting, then test group
        g = j % 5
        assert seed == 0 and hp == T2.GRID[j // 5]
        assert idx == [i for i, r in enumerate(rows) if int(r["group"]) not in (g, (g + 1) % 5) and r["label"] in TWO]
    assert scored == [int(((group == (g + 1) % 5) & two).sum()) for _ in range(18) for g in range(5)]
    rec = json.load(open(os.path.join(site, "cmp", "r2", "search_real.json"), encoding="utf-8"))
    assert [tuple(x[k] for k in ("lr", "epochs", "dropout")) for x in rec["grid"]] == T2.GRID
    assert len(rec["val_macro_f1"]) == 18 and all(len(v) == 5 for v in rec["val_macro_f1"])
    assert rec["mean"] == [float(np.mean(v)) for v in rec["val_macro_f1"]]
    assert rec["chosen_index"] == T2.choose(rec["mean"])
    best = T2.GRID[rec["chosen_index"]]
    assert tuple(rec["chosen"][k] for k in ("lr", "epochs", "dropout")) == best
    # the recorded scores of one setting, recomputed from the list and the feature file
    ids, feats, _, _ = TH._load_npz(os.path.join(site, "features", "cmp2_real.npz"))
    pos = {s: i for i, s in enumerate(ids)}
    Xl = feats[[pos[r["sample_id"]] for r in rows]]
    yl = np.array([TWO.index(r["label"]) if r["label"] in TWO else -1 for r in rows])
    lr, ep, do = T2.GRID[5]
    want, differs = [], False
    for g in range(5):
        tr = np.array([int(r["group"]) not in (g, (g + 1) % 5) and r["label"] in TWO for r in rows])
        va = np.array([int(r["group"]) == (g + 1) % 5 and r["label"] in TWO for r in rows])
        st = real(Xl[tr], yl[tr], 0, n_classes=2, lr=lr, epochs=ep, dropout=do)
        p = TH.predict_proba(T2.head_of(st, do), Xl[va]).argmax(1)
        per = []
        for c in sorted(set(yl[va].tolist())):  # the F1 of each class present, by its definition
            tp = int(((p == c) & (yl[va] == c)).sum())
            per.append(2 * tp / (int((p == c).sum()) + int((yl[va] == c).sum())))
        want.append(float(np.mean(per)))
        differs |= bool((p != p[::-1]).any())
    assert differs  # the validation rows are not all predicted alike, so their order matters
    assert rec["val_macro_f1"][5] == pytest.approx(want, abs=1e-12)
    for j, (idx, seed, hp, _) in enumerate(seen[n_search:]):  # final: seed, then group, on four groups
        g = j % 5
        assert seed == (0, 1)[j // 5] and hp == best
        assert idx == [i for i, r in enumerate(rows) if int(r["group"]) != g and r["label"] in TWO]
    for variant in TH.VARIANTS:
        assert sorted(os.listdir(os.path.join(site, "preds_cmp", variant))) == ["cmp2_real_hp_seed0.csv",
                                                                                "cmp2_real_hp_seed1.csv"]
        r = read_csv(pred(site, "preds_cmp", variant, "cmp2_real_hp_seed1"))
        assert {x["model"] for x in r} == {"cmp2_real_hp"} and {x["seed"] for x in r} == {"1"}
    raw = open(os.path.join(site, "cmp", "r2", "search_real.json"), encoding="utf-8").read()
    assert not any(w in raw for w in LABEL_WORDS)


def test_search2_tie_goes_to_the_first_setting_and_d8_equals_round1(site, monkeypatch):
    make_part2(site, "real")
    CT.part2("real", log=QUIET)
    monkeypatch.setattr(T2, "f1_present", lambda y, p: 0.5)
    T2.search2("real", seeds=(0,), log=QUIET)
    rec = json.load(open(os.path.join(site, "cmp", "r2", "search_real.json"), encoding="utf-8"))
    assert rec["chosen_index"] == 0 and rec["chosen"] == {"lr": 3e-4, "epochs": 10, "dropout": 0.1}
    # with D8's setting chosen, the hp model is round 1's model
    monkeypatch.setattr(T2, "choose", lambda means: 8)
    other = os.path.join(site, "alt")
    T2.search2("real", seeds=(0,), out_root=other, log=QUIET)
    for variant in TH.VARIANTS:
        assert body(pred(other, "preds_cmp", variant, "cmp2_real_hp_seed0"), "cmp2_real_hp") == body(
            pred(site, "preds_cmp", variant, "cmp2_real_seed0"), "cmp2_real")


def test_search1_scores_validation_rows_and_trains_on_train_rows(site, monkeypatch):
    rows = make_part1(site, "cmp1_kat1mixed")
    n_tr = sum(r["split"] == "train" for r in rows)
    seen, real = [], T2.fitn

    def spy(X, y, seed, **kw):
        seen.append((len(X), np.asarray(y).tolist(), seed, (kw["lr"], kw["epochs"], kw["dropout"]), kw["n_classes"]))
        return real(X, y, seed, **kw)

    monkeypatch.setattr(T2, "fitn", spy)
    T2.search1("cmp1_kat1mixed", log=QUIET)
    assert len(seen) == 18 + 3
    y_tr = [TH.CLASSES.index(r["label"]) for r in rows if r["split"] == "train"]
    assert all(n == n_tr and y == y_tr and c == 3 for n, y, _, _, c in seen)
    assert [hp for *_, hp, _ in seen[:18]] == T2.GRID and [s for _, _, s, _, _ in seen[:18]] == [0] * 18
    rec = json.load(open(os.path.join(site, "cmp", "r2", "search_cmp1_kat1mixed.json"), encoding="utf-8"))
    assert len(rec["val_macro_f1"]) == 18 and rec["chosen_index"] == T2.choose(rec["val_macro_f1"])
    best = T2.GRID[rec["chosen_index"]]
    assert [(s, hp) for _, _, s, hp, _ in seen[18:]] == [(0, best), (1, best), (2, best)]
    # the recorded score is the macro-F1 of the validation rows
    ids, feats, _, _ = TH._load_npz(os.path.join(site, "features", "cmp1_kat1mixed.npz"))
    pos = {s: i for i, s in enumerate(ids)}
    va = [r for r in rows if r["split"] == "val"]
    Xv = feats[[pos[r["sample_id"]] for r in va]]
    tr = [r for r in rows if r["split"] == "train"]
    Xt = feats[[pos[r["sample_id"]] for r in tr]]
    st = real(Xt, np.array(y_tr), 0, n_classes=3, lr=T2.GRID[5][0], epochs=T2.GRID[5][1], dropout=T2.GRID[5][2])
    f1 = TH.macro_f1([TH.CLASSES.index(r["label"]) for r in va],
                     TH.predict_proba(T2.head_of(st, T2.GRID[5][2]), Xv).argmax(1))[0]
    assert rec["val_macro_f1"][5] == f1
    for variant in TH.VARIANTS:
        for folder in ("preds_cmp", "preds_cmp_restricted"):
            assert sorted(os.listdir(os.path.join(site, folder, variant))) == [f"cmp1_kat1mixed_hp_seed{s}.csv"
                                                                               for s in range(3)]
        head, blob = TH.load_head(os.path.join(site, "cmp", "models", "cmp1_kat1mixed_hp_seed2.pt"))
        assert blob["arch"]["dropout"] == best[2] and blob["seed"] == 2
        _, X, *_ = TH._real_inputs(site, variant)
        p = TH.predict_proba(head, X)
        r = read_csv(pred(site, "preds_cmp", variant, "cmp1_kat1mixed_hp_seed2"))
        assert [float(x["p_concrete"]) for x in r] == pytest.approx(p[:, 2].tolist(), abs=1e-6)
        q = read_csv(pred(site, "preds_cmp_restricted", variant, "cmp1_kat1mixed_hp_seed2"))
        assert [float(x["p_concrete"]) for x in q] == pytest.approx(CT.restrict(p)[:, 2].tolist(), abs=1e-6)
        assert {x["model"] for x in q} == {"cmp1_kat1mixed_hp"} and {x["seed"] for x in q} == {"2"}


# ----------------------------------------------------------------------------------------------------- freeze
def test_expected_files_per_item(site):
    n = {i: len(T2.expected_files(i, site)) for i in T2.ITEMS}
    assert n == {"seeds": 2 * 2 * (5 + 2), "realtwin": 2 * 3, "curve": 2 * 3 * 10, "search": 2 * 3 * (5 + 2)}
    names = {os.path.basename(p) for p in T2.expected_files("curve", site)}
    assert "cmp3_real_k04_seed0.csv" in names and "cmp3_simreal_kall_seed2.csv" in names
    assert not any("seed0" in os.path.basename(p) for p in T2.expected_files("seeds", site))
    assert all("_hp_seed" in os.path.basename(p) for p in T2.expected_files("search", site))


def test_freeze_lists_the_expected_files_once(site):
    files = T2.expected_files("realtwin", site)
    for i, p in enumerate(files[:-1]):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"x%d\n" % i)
    with pytest.raises(FileNotFoundError):
        T2.freeze("realtwin", log=QUIET)
    with open(files[-1], "wb") as f:
        f.write(b"last\n")
    stray = os.path.join(site, "preds_cmp", "noise", "cmp2_realtwin_seed7.csv")
    open(stray, "w").close()
    path = T2.freeze("realtwin", log=QUIET)
    assert path == os.path.join(site, "freeze", "cmp_r2_realtwin.sha256")
    lines = open(path, encoding="utf-8").read().splitlines()
    assert lines[0].startswith("#") and len(lines) == 1 + len(files)
    got = {ln.split(" *")[1]: ln.split(" *")[0] for ln in lines[1:]}
    want = {os.path.relpath(p, CT.ROOT).replace("\\", "/"): TH.sha256_file(p) for p in files}
    assert got == want and all("\\" not in k and k.startswith("work/out/cmp728/preds_cmp/") for k in got)
    with pytest.raises(RuntimeError, match="never rewritten"):
        T2.freeze("realtwin", log=QUIET)
    with pytest.raises(RuntimeError, match="frozen"):
        T2.realtwin(log=QUIET)
    with pytest.raises(ValueError):
        T2.freeze("part1", log=QUIET)


# ----------------------------------------------------------------------------------------------------- output
def test_no_label_word_in_the_output_or_the_records(site, capsys):
    make_all(site)
    T2.main(["seeds", "--seed", "1"])
    T2.realtwin(seeds=(0,))
    T2.curve(seeds=(0,), ks=(4, "all"))
    T2.search2("twin", seeds=(0,))
    T2.search1("cmp1_gercekci", seeds=(0,))
    out = capsys.readouterr()
    text = out.out + out.err
    assert "rows per group and floor" in text and "search" in text
    for p in glob.glob(os.path.join(site, "cmp", "models", "cmp[23]_*.json")) + glob.glob(
            os.path.join(site, "cmp", "models", "*_hp_*.json")) + glob.glob(os.path.join(site, "cmp", "r2", "*.json")):
        with open(p, encoding="utf-8") as f:
            text += f.read()
    assert len(glob.glob(os.path.join(site, "cmp", "r2", "*.json"))) == 2
    for word in LABEL_WORDS:
        assert word not in text
    for bad in ("count", "weights\""):
        assert bad not in text.replace("class-balanced", "")
