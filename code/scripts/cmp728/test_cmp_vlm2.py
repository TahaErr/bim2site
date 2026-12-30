"""Tests of cmp_vlm2.py (round 2, protocol D124 (a) 2 and (b) 6). No GPU, synthetic data only."""
import csv
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cmp_vlm as V      # noqa: E402
import cmp_vlm2 as W     # noqa: E402


def row(col, t, label, group, floor="Kat_1", src="real"):
    item = f"{col}_t{t:07.2f}"
    return {"sample_id": f"{src}_{item}", "path": f"/x/{src}/{item}.jpg", "sha256": "0" * 64, "source": src,
            "floor": floor, "column_id": col, "view_item": item, "split": "", "group": str(group), "label": label}


def times_of(rows):
    return {r["view_item"]: float(r["view_item"].rsplit("_t", 1)[1]) for r in rows}


def synth(src="real"):
    rows = []
    for c in range(10):                                   # 10 columns, groups 0-4, 40 views each
        col = f"{'1d' if c < 6 else '2d'}_C{c:02d}"
        label = "formwork" if c == 3 else ("starter_bars" if c == 7 else "concrete")
        for k in range(40):
            rows.append(row(col, 3.0 * k + c, label, c % 5, "Kat_1" if c < 6 else "Kat_2", src))
    return rows


# ---------------------------------------------------------------- cap and spacing
def test_cap_indices_takes_all_up_to_cap():
    assert W.cap_indices(1) == [0]
    assert W.cap_indices(24) == list(range(24))


def test_cap_indices_linspace_rounded_unique():
    idx = W.cap_indices(100)
    assert idx == [int(v) for v in np.round(np.linspace(0, 99, 24))]
    assert len(idx) == 24 and idx[0] == 0 and idx[-1] == 99 and idx == sorted(set(idx))
    idx = W.cap_indices(25)
    assert len(idx) <= 24 and idx == sorted(set(idx)) and idx[0] == 0 and idx[-1] == 24


def test_cap_column_spaces_by_time_not_by_list_order():
    rows = [row("1d_A", float(k), "concrete", 0) for k in range(100)]
    # the times run against the name order, so a sort by view_item name gives another result
    times = {r["view_item"]: float(99 - k) for k, r in enumerate(rows)}
    shuffled = [rows[j] for j in np.random.default_rng(5).permutation(100)]
    got = W.cap_column(shuffled, times)
    want_t = [float(v) for v in np.round(np.linspace(0, 99, 24))]
    assert [times[r["view_item"]] for r in got] == want_t
    assert got == [rows[99 - int(t)] for t in want_t]


def test_cap_column_refuses_view_without_time():
    with pytest.raises(SystemExit):
        W.cap_column([row("1d_A", 1.0, "concrete", 0)], {})


# ---------------------------------------------------------------- formwork repetition
def test_repeat_formwork_cycles_in_order():
    f = [row("1d_F", float(k), "formwork", 0) for k in range(2)]
    c = [row("1d_C", float(k), "concrete", 0) for k in range(10)]
    got = W.repeat_formwork([c[0], f[0], c[1], f[1]] + c[2:])
    assert got[:12] == [c[0], f[0], c[1], f[1]] + c[2:]
    assert got[12:] == [f[0], f[1]]                       # ceil(10 / 3) = 4 formwork rows in all
    got = W.repeat_formwork(f[:1] + c[:7])                # ceil(7 / 3) = 3
    assert got[8:] == [f[0], f[0]]


def test_repeat_formwork_no_formwork_or_enough():
    c = [row("1d_C", float(k), "concrete", 0) for k in range(5)]
    f = [row("1d_F", float(k), "formwork", 0) for k in range(2)]
    assert W.repeat_formwork(c) == c
    assert W.repeat_formwork(f + c) == f + c              # ceil(5 / 3) = 2


# ---------------------------------------------------------------- part2 rows
def test_part2_rows_selection_and_order():
    rows = synth()
    got = W.part2_rows(rows, times_of(rows), 3)
    assert all(r["group"] != "3" and r["label"] in ("formwork", "concrete") for r in got)
    n_col = {}
    for r in {r["sample_id"]: r for r in got}.values():
        n_col[r["column_id"]] = n_col.get(r["column_id"], 0) + 1
    assert set(n_col) == {f"{'1d' if c < 6 else '2d'}_C{c:02d}" for c in (0, 1, 2, 4, 5, 6, 9)}
    assert set(n_col.values()) == {24}
    # column 3 (formwork) is in the test group: no formwork, no repetition
    assert len(got) == 7 * 24
    # the order is one default_rng(0) permutation of the rows sorted by column and time
    base = sorted(got, key=lambda r: (r["column_id"], r["view_item"]))
    assert got == [base[j] for j in np.random.default_rng(0).permutation(len(base))]


def test_part2_rows_repeats_formwork():
    rows = synth()
    got = W.part2_rows(rows, times_of(rows), 0)           # trains on columns 1,2,3,4,6,8,9 (7 is starter_bars)
    n_f = sum(r["label"] == "formwork" for r in got)
    n_c = sum(r["label"] == "concrete" for r in got)
    assert n_c == 6 * 24 and n_f == 48 and len({r["sample_id"] for r in got if r["label"] == "formwork"}) == 24


def test_real_and_twin_get_the_same_views_in_the_same_order():
    real, twin = synth("real"), synth("twin")
    twin = [twin[j] for j in np.random.default_rng(9).permutation(len(twin))]     # another list order
    times = times_of(real)
    for g in range(5):
        a, b = W.part2_rows(real, times, g), W.part2_rows(twin, times, g)
        assert [r["view_item"] for r in a] == [r["view_item"] for r in b]
        assert {r["source"] for r in b} == {"twin"}
        W.assert_same_views(a, b)
    with pytest.raises(SystemExit):
        W.assert_same_views(a, b[1:] + b[:1])


def test_part2_rows_refuses_bad_group():
    with pytest.raises(SystemExit):
        W.part2_rows(synth(), {}, 5)


def test_rows_per_floor_has_no_label_key():
    rows = synth()
    got = W.rows_per_floor(W.part2_rows(rows, times_of(rows), 3))
    assert got == {"Kat_1": 5 * 24, "Kat_2": 2 * 24}


# ---------------------------------------------------------------- two words
def test_prompt_and_two_words_patch():
    assert W.PROMPT2 == V.PROMPT.replace("Answer with one word: concrete, formwork or starter.",
                                         "Answer with one word: formwork or concrete.")
    assert W.PROMPT2 != V.PROMPT and W.PROMPT2.endswith("Answer with one word: formwork or concrete.")
    before = (V.PROMPT, V.CLASSES, dict(V.ANSWER))
    with W.two_words():
        assert V.PROMPT == W.PROMPT2 and V.CLASSES == ("formwork", "concrete")
        assert V.ANSWER == {"formwork": "formwork", "concrete": "concrete"}
    assert (V.PROMPT, V.CLASSES, V.ANSWER) == before
    with pytest.raises(RuntimeError):
        with W.two_words():
            raise RuntimeError("x")
    assert (V.PROMPT, V.CLASSES, V.ANSWER) == before


def test_two_word_readout():
    p = W.probs3([[0.0, np.log(3.0)], [-1.0, -1.0], [5.0, 0.0]])
    assert p.shape == (3, 3) and np.all(p[:, 0] == 0)
    assert np.allclose(p[0], [0, 0.25, 0.75]) and np.allclose(p[1], [0, 0.5, 0.5])
    body = V.predictions_csv(["a", "b", "c"], "cmp2_vlm3b_real", p).decode().splitlines()
    assert body[0] == ",".join(V.PRED_COLUMNS)
    assert [ln.split(",")[3] for ln in body[1:]] == ["concrete", "formwork", "formwork"]    # tie -> formwork
    assert all(ln.split(",")[4] == "0" for ln in body[1:])


# ---------------------------------------------------------------- crops of a group, assemble
def crops_and_groups(n_cols=12):
    crops = []
    for v in V.VARIANTS:
        for c in range(n_cols):
            for tour in range(2):
                crops.append({"crop_id": f"{v}_1d_C{c:02d}_tour{tour}", "variant": v, "column_id": f"1d_C{c:02d}",
                              "abs_path": f"/x/{v}_{c}_{tour}.jpg"})
    groups = {f"1d_C{c:02d}": c % 5 for c in range(n_cols - 2)}        # the last two columns have no group
    return crops, groups


def test_group_crops_group0_takes_columns_without_group():
    crops, groups = crops_and_groups()
    parts = [W.group_crops(crops, groups, g) for g in range(5)]
    ids = [c["crop_id"] for p in parts for c in p]
    assert sorted(ids) == sorted(c["crop_id"] for c in crops)
    assert {c["column_id"] for c in parts[0]} == {"1d_C00", "1d_C05", "1d_C10", "1d_C11"}
    assert {c["column_id"] for c in parts[1]} == {"1d_C01", "1d_C06"}


def write_groups(out, source, crops, groups, skip=()):
    for g in range(5):
        if g in skip:
            continue
        part = W.group_crops(crops, groups, g)
        p = W.probs3(np.arange(2 * len(part), dtype=float).reshape(-1, 2) % 3)
        V.write_new(W.group_file(out, source, g),
                    V.predictions_csv([c["crop_id"] for c in part], f"cmp2_vlm3b_{source}", p))


def test_assemble_ok(tmp_path):
    out = str(tmp_path)
    crops, groups = crops_and_groups()
    write_groups(out, "twin", crops, groups)
    paths = W.assemble("twin", out, crops, groups, n_per_variant=24)
    assert [os.path.relpath(p, out).replace("\\", "/") for p in paths] == [
        "preds_cmp/noise/cmp2_vlm3b_twin_seed0.csv", "preds_cmp/zero/cmp2_vlm3b_twin_seed0.csv"]
    for v, p in zip(V.VARIANTS, paths):
        with open(p, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert [r["crop_id"] for r in rows] == [c["crop_id"] for c in crops if c["variant"] == v]
        assert {r["model"] for r in rows} == {"cmp2_vlm3b_twin"} and {r["seed"] for r in rows} == {"0"}
        assert {r["p_starter_bars"] for r in rows} == {"0"} and {r["pred"] for r in rows} <= {"formwork", "concrete"}
    with pytest.raises(SystemExit):                       # never overwritten
        W.assemble("twin", out, crops, groups, n_per_variant=24)


def test_assemble_refuses_missing_group(tmp_path):
    crops, groups = crops_and_groups()
    write_groups(str(tmp_path), "real", crops, groups, skip=(2,))
    with pytest.raises(SystemExit, match="group 2"):
        W.assemble("real", str(tmp_path), crops, groups, n_per_variant=24)


def _rewrite(path, fn):
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines()
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(fn(lines)) + "\n")


def test_assemble_refuses_duplicate_missing_and_foreign_crop(tmp_path):
    crops, groups = crops_and_groups()
    for k, fn in enumerate([lambda ln: ln + [ln[1]],                                   # duplicate in a file
                            lambda ln: ln[:-1],                                         # a crop is missing
                            lambda ln: ln + ["noise_1d_C01_tour0" + ln[1][ln[1].index(","):]],   # other group's crop
                            lambda ln: [ln[0]] + [x.replace("cmp2_vlm3b_real", "other") for x in ln[1:]]]):
        out = str(tmp_path / f"c{k}")
        write_groups(out, "real", crops, groups)
        _rewrite(W.group_file(out, "real", 0), fn)
        with pytest.raises(SystemExit):
            W.assemble("real", out, crops, groups, n_per_variant=24)
        assert not os.path.exists(os.path.join(out, "preds_cmp"))
    out = str(tmp_path / "count")
    write_groups(out, "real", crops, groups)
    with pytest.raises(SystemExit):                       # 24 per variant, not 300
        W.assemble("real", out, crops, groups)


# ---------------------------------------------------------------- seeds
def gercekci_list(n=30):
    return [{"sample_id": f"g_{k:03d}", "path": f"/x/{k}.jpg", "sha256": "0" * 64, "source": "gercekci-v2",
             "floor": "", "column_id": "", "view_item": "", "split": "train" if k % 5 else "val", "group": "",
             "label": V.CLASSES[k % 3]} for k in range(n)]


def test_seed_rows_same_draw_other_order():
    lst = gercekci_list()
    drawn = V.draw_rows(lst)
    for k in (1, 2):
        got = W.seed_rows(lst, k)
        assert got == [drawn[j] for j in np.random.default_rng(k).permutation(len(drawn))]
        assert sorted(r["sample_id"] for r in got) == sorted(r["sample_id"] for r in drawn)
    assert W.seed_rows(lst, 1) != W.seed_rows(lst, 2) != drawn
    with pytest.raises(SystemExit):
        W.seed_rows(lst, 0)


def test_seeded_names_and_restore(tmp_path):
    out = str(tmp_path)
    before = (V.SEED, dict(V.TRAIN), V.adapter_dir)
    ids = {v: [f"{v}_a", f"{v}_b"] for v in V.VARIANTS}
    probs = {v: np.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]]) for v in V.VARIANTS}
    with W.seeded(2):
        assert V.SEED == 2 and V.TRAIN["seed"] == 2 and V.TRAIN["lr"] == before[1]["lr"]
        assert V.adapter_dir(out) == os.path.join(out, "cmp", "vlm", "cmp1_vlm3b_gercekci_s2")
        paths = V.write_predictions(out, V.FT_MODEL, ids, probs)
    assert (V.SEED, V.TRAIN, V.adapter_dir) == before
    rel = sorted(os.path.relpath(p, out).replace("\\", "/") for p in paths)
    assert rel == ["preds_cmp/noise/cmp1_vlm3b_gercekci_seed2.csv", "preds_cmp/zero/cmp1_vlm3b_gercekci_seed2.csv",
                   "preds_cmp_restricted/noise/cmp1_vlm3b_gercekci_seed2.csv",
                   "preds_cmp_restricted/zero/cmp1_vlm3b_gercekci_seed2.csv"]
    assert sorted(p.replace("\\", "/") for p in W.seed_pred_paths(out, 2)) == sorted(p.replace("\\", "/") for p in paths)
    with open(paths[0], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["seed"] for r in rows} == {"2"} and [r["pred"] for r in rows] == ["formwork", "starter_bars"]
    with pytest.raises(SystemExit):
        with W.seeded(0):
            pass


def test_cli_seed_choices():
    ap = W.build_parser()
    assert ap.parse_args(["seed", "--seed", "1"]).seed == 1
    with pytest.raises(SystemExit):
        ap.parse_args(["seed", "--seed", "0"])
    a = ap.parse_args(["part2", "--source", "twin", "--group", "4"])
    assert (a.source, a.group, a.dry_run) == ("twin", 4, False)
    with pytest.raises(SystemExit):
        ap.parse_args(["part2", "--source", "mixed", "--group", "0"])


# ---------------------------------------------------------------- freeze
def _touch(path, data=b"x\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def test_freeze_vlmcv(tmp_path):
    root = str(tmp_path)
    out = os.path.join(root, "work", "out", "cmp728")
    files = [W.cv_pred_path(out, v, s) for s in W.SOURCES for v in V.VARIANTS]
    for p in files[:-1]:
        _touch(p)
    with pytest.raises(SystemExit):                       # a file is missing
        W.freeze("vlmcv", root, out)
    _touch(files[-1])
    dst = W.freeze("vlmcv", root, out)
    assert dst.replace("\\", "/").endswith("freeze/cmp_r2_vlmcv.sha256")
    lines = open(dst, encoding="utf-8").read().splitlines()
    assert lines[0].startswith("#") and len(lines) == 5
    assert [ln.split(" *")[1] for ln in lines[1:]] == sorted(
        f"work/out/cmp728/preds_cmp/{v}/cmp2_vlm3b_{s}_seed0.csv" for s in W.SOURCES for v in V.VARIANTS)
    assert all(ln.split(" *")[0] == V.sha256_file(files[0]) for ln in lines[1:])
    with pytest.raises(SystemExit):                       # never rewritten
        W.freeze("vlmcv", root, out)


def test_freeze_vlmseeds(tmp_path):
    root = str(tmp_path)
    out = os.path.join(root, "work", "out", "cmp728")
    files = [p for k in (1, 2) for p in W.seed_pred_paths(out, k)]
    assert len(files) == 8
    for p in files[1:]:
        _touch(p)
    with pytest.raises(SystemExit):
        W.freeze("vlmseeds", root, out)
    _touch(files[0])
    dst = W.freeze("vlmseeds", root, out)
    lines = open(dst, encoding="utf-8").read().splitlines()
    assert dst.replace("\\", "/").endswith("freeze/cmp_r2_vlmseeds.sha256") and len(lines) == 9
    assert sum("preds_cmp_restricted/" in ln for ln in lines) == 4
    with pytest.raises(SystemExit):
        W.freeze("other", root, out)
