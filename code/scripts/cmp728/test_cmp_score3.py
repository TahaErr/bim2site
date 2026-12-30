"""test_cmp_score3.py -- tests of cmp_score3.py (protocol D126). A synthetic tree in a temp folder only.

Run: PYTHONIOENCODING=utf-8 python -B -m pytest scripts/cmp728/test_cmp_score3.py -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
import test_cmp_score as T1  # noqa: E402  (round 1's synthetic tree; only its helper functions are used)
import test_cmp_score2 as T2  # noqa: E402  (round 2's synthetic tree; only its helper functions are used)
import cmp_score3 as M  # noqa: E402

W = T1.W
VARIANTS = T1.VARIANTS
KS = ("04", "08", "16", "32", "all")
FT = tuple(f"cmp3_ft_k{k}" for k in ("00",) + KS)
Q = {m: 0.55 + 0.07 * i for i, m in enumerate(FT)}
LABEL_WORDS = S.LABEL_VALUES


def make_tree(base: Path) -> Path:
    """Round 2's synthetic tree plus the 36 fine-tuning files and their freeze list."""
    T2.make_tree(base)
    rels = [T1.put(base, f"{W}/preds_cmp/{v}/{m}_seed{s}.csv",
                   T1.pred_csv(m, s, T1.planted(v, Q[m], ("r3", m, s, v))))
            for v in VARIANTS for m in FT for s in (0, 1, 2)]
    T1.write_list(base, "cmp_r3_ft.sha256", rels)
    return base


@pytest.fixture(autouse=True)
def small_b(monkeypatch):
    assert (M.B, M.SEED) == (10000, 0)                    # the registered values
    monkeypatch.setattr(M, "B", 300)                      # fewer draws, for speed only


def run(base: Path, capsys) -> tuple[int, str, str]:
    rc = M.main(["--root", str(base)])
    got = capsys.readouterr()
    return rc, got.out, got.err


def outputs(base: Path) -> tuple[Path, Path]:
    return base / W / "scores" / "cmp_round3_ft.json", base / W / "scores" / "cmp_round3_ft.md"


def assert_refused(base: Path, capsys, word: str) -> None:
    rc, out, err = run(base, capsys)
    assert rc == 1 and "refused" in err and word in err, err
    assert not outputs(base)[0].exists() and not outputs(base)[1].exists()
    assert not any(w in out + err for w in LABEL_WORDS)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """One complete run, shared by the read-only tests."""
    base = make_tree(tmp_path_factory.mktemp("full"))
    mp = pytest.MonkeyPatch()
    mp.setattr(M, "B", 300)
    calls, real = [], S.evaluate
    mp.setattr(S, "evaluate", lambda *a, **k: (calls.append((sorted(a[2]), list(a[3]), a[4], a[5])), real(*a, **k))[1])
    try:
        assert M.main(["--root", str(base)]) == 0
    finally:
        mp.undo()
    doc = json.loads(outputs(base)[0].read_text(encoding="utf-8"))
    return base, doc, outputs(base)[1].read_text(encoding="utf-8"), calls


def test_models_seeds_and_pairs():
    assert M.FT_MODELS == FT and M.SEEDS == (0, 1, 2)
    assert M.MODELS == FT + tuple(f"cmp3_{c}_k{k}" for c in ("real", "simreal") for k in KS)
    assert M.PAIRS == tuple((f"cmp3_ft_k{k}", f"cmp3_{c}_k{k}") for k in KS for c in ("real", "simreal"))
    assert not any("k00" in a or "k00" in b for a, b in M.PAIRS)  # k00 is compared with nothing
    assert M.LISTS == {"cmp_r3_ft.sha256": FT, "cmp_r2_curve.sha256": M.MODELS[6:]}
    assert M.FLOOR_SETS == {"both": ["Kat_1", "Kat_2"], "kat2": ["Kat_2"], "kat1": ["Kat_1"]}


def test_one_evaluation_per_variant_and_floor_set_over_all_runs(full):
    _, doc, _, calls = full
    runs = sorted((m, s) for m in M.MODELS for s in (0, 1, 2))
    assert len(runs) == 48
    assert calls == [(runs, floors, 300, 0) for _ in VARIANTS for floors in M.FLOOR_SETS.values()]
    assert doc["settings"] == {"bootstrap_b": 300, "bootstrap_seed": 0, "floor_sets": M.FLOOR_SETS,
                               "variants": list(VARIANTS), "seeds": [0, 1, 2]}
    assert doc["scorer"]["sha256"] == T1.sha(HERE / "score.py")


def test_values_are_the_scorers_seed_means_and_differences(full):
    base, doc, _, _ = full
    for variant in VARIANTS:
        for name, floors in M.FLOOR_SETS.items():
            e = doc["variants"][variant][name]
            assert list(e["models"]) == list(M.MODELS)
            assert list(e["differences"]) == [f"{a}-{b}" for a, b in M.PAIRS]
            for m in M.MODELS:
                t = e["models"][m]
                assert t["status"] == "evaluated" and t["seeds"] == [0, 1, 2] and t["complete"]
                assert t["macro_f1"] == pytest.approx(sum(t["per_seed"].values()) / 3)
                assert t["ci95"][0] <= t["macro_f1"] <= t["ci95"][1]
                assert not any("confusion" in k or "per_class" in k for k in t)  # no count by label in the file
            for a, b in M.PAIRS:
                d = e["differences"][f"{a}-{b}"]
                assert d["status"] == "evaluated" and d["complete"]
                assert d["value"] == pytest.approx(e["models"][a]["macro_f1"] - e["models"][b]["macro_f1"])
    # one run recomputed with the scorer alone: cmp3_ft_k16, seed 1, noise, Kat_2
    crops = [c for c in T1.SITE.crops["noise"] if c.floor == "Kat_2"]
    preds = T1.planted("noise", Q["cmp3_ft_k16"], ("r3", "cmp3_ft_k16", 1, "noise"))
    ev = S.evaluate(crops, T2.LABELS, {("x", 0): preds}, ["Kat_2"], 10, 0)
    got = doc["variants"]["noise"]["kat2"]["models"]["cmp3_ft_k16"]["per_seed"]["1"]
    assert got == pytest.approx(float(ev.runs[("x", 0)]["macro_f1"]))
    high = doc["variants"]["noise"]["both"]["models"]
    assert high["cmp3_ft_kall"]["macro_f1"] > high["cmp3_ft_k00"]["macro_f1"]  # the planted order (0.90 vs 0.55)


def test_inputs_are_listed_with_their_list(full):
    base, doc, _, _ = full
    assert len(doc["inputs"]["predictions"]) == 2 * 16 * 3
    for f in doc["inputs"]["predictions"]:
        assert f["sha256"] == T1.sha(base / f["path"])
        assert f["list"] == ("cmp_r3_ft.sha256" if "/cmp3_ft_" in f["path"] else "cmp_r2_curve.sha256")
    assert set(doc["hash_lists"]) == {"cmp_r3_ft.sha256", "cmp_r2_curve.sha256"}
    for name, rec in doc["hash_lists"].items():
        assert rec["sha256"] == T1.sha(base / W / "freeze" / name)


def test_md_is_a_table_of_models_and_differences(full):
    _, doc, md, _ = full
    assert not any(w in md for w in LABEL_WORDS)
    for variant in VARIANTS:
        sets = doc["variants"][variant]
        part = md.split(f"## Variant {variant}")[1].split("## ")[0]
        for m in M.MODELS:
            t = sets["both"]["models"][m]
            cell = f"{t['macro_f1']:.3f} ({t['ci95'][0]:.3f} to {t['ci95'][1]:.3f})"
            assert f"| {m} | 0, 1, 2 | {cell} |" in part
        for a, b in M.PAIRS:
            d = sets["both"]["differences"][f"{a}-{b}"]
            assert f"| {a} - {b} | {d['value']:+.3f} ({d['ci95'][0]:.3f} to {d['ci95'][1]:.3f}) |" in part
        assert sum(ln.startswith("| cmp3_ft_k00") for ln in part.splitlines()) == 1  # a model row, no difference
    assert doc["markdown"]["sha256"] == T1.sha(md.encode("utf-8"))
    assert "exploratory" in md


def test_stdout_holds_no_label_word(tmp_path, capsys):
    rc, out, err = run(make_tree(tmp_path), capsys)
    assert rc == 0 and "cmp_round3_ft.json" in out
    assert not any(w in out + err for w in LABEL_WORDS)


@pytest.mark.parametrize("rel", [f"{W}/preds_cmp/noise/cmp3_ft_k00_seed0.csv",
                                 f"{W}/preds_cmp/zero/cmp3_ft_kall_seed2.csv",
                                 f"{W}/preds_cmp/noise/cmp3_real_k08_seed1.csv",
                                 f"{W}/preds_cmp/zero/cmp3_simreal_k32_seed0.csv"])
def test_refuses_a_hash_mismatch(tmp_path, capsys, monkeypatch, rel):
    base = make_tree(tmp_path)
    path = base / rel
    path.write_bytes(path.read_bytes() + b"\n")           # another byte, still parseable
    parsed = []
    monkeypatch.setattr(S, "read_predictions", lambda *a, **k: parsed.append(a))
    assert_refused(base, capsys, "differs")
    assert not parsed                                     # verified before anything is parsed


@pytest.mark.parametrize("name", ["cmp_r3_ft.sha256", "cmp_r2_curve.sha256"])
def test_refuses_a_missing_list(tmp_path, capsys, name):
    base = make_tree(tmp_path)
    (base / W / "freeze" / name).unlink()
    assert_refused(base, capsys, name)


@pytest.mark.parametrize("name, word", [("cmp_r3_ft.sha256", "preds_cmp/zero/cmp3_ft_k04_seed2"),
                                        ("cmp_r2_curve.sha256", "preds_cmp/noise/cmp3_simreal_kall_seed1")])
def test_refuses_a_list_without_an_expected_file(tmp_path, capsys, name, word):
    base = make_tree(tmp_path)
    assert T2.drop_lines(base / W / "freeze" / name, word) == 1
    assert_refused(base, capsys, word)


def test_a_file_is_verified_against_its_own_list_only(tmp_path, capsys):
    """A cmp3_ft file listed in the curve's list (and not in its own) is not accepted."""
    base = make_tree(tmp_path)
    word = "preds_cmp/noise/cmp3_ft_k08_seed0"
    ft_list, curve_list = base / W / "freeze" / "cmp_r3_ft.sha256", base / W / "freeze" / "cmp_r2_curve.sha256"
    line = [ln for ln in ft_list.read_text(encoding="utf-8").splitlines() if word in ln]
    assert T2.drop_lines(ft_list, word) == 1
    curve_list.write_text(curve_list.read_text(encoding="utf-8") + line[0] + "\n", encoding="utf-8", newline="")
    assert_refused(base, capsys, word)


def test_refuses_a_listed_file_that_is_missing(tmp_path, capsys):
    base = make_tree(tmp_path)
    (base / W / "preds_cmp" / "noise" / "cmp3_ft_k16_seed1.csv").unlink()
    assert_refused(base, capsys, "cmp3_ft_k16_seed1")


def test_refuses_a_scorer_that_is_not_the_frozen_one(tmp_path, capsys, monkeypatch):
    base = make_tree(tmp_path)
    monkeypatch.setattr(M.M, "FROZEN_SCORER_SHA256", "0" * 64)
    assert_refused(base, capsys, "frozen scorer")


def test_refuses_missing_labels(tmp_path, capsys):
    base = make_tree(tmp_path)
    (base / W / "labels" / "user_kat12" / "user_labels_pass1.json").unlink()
    assert_refused(base, capsys, "missing")


@pytest.mark.parametrize("name", ["cmp_round3_ft.json", "cmp_round3_ft.md"])
def test_refuses_an_existing_output(tmp_path, capsys, name):
    base = make_tree(tmp_path)
    T1.put(base, f"{W}/scores/{name}", b"kept")
    rc, _, err = run(base, capsys)
    assert rc == 1 and "never overwritten" in err
    assert (base / W / "scores" / name).read_bytes() == b"kept"
    assert sorted(p.name for p in (base / W / "scores").iterdir()) == [name]


def test_second_run_does_not_overwrite(full, capsys):
    base = full[0]
    before = [p.read_bytes() for p in outputs(base)]
    rc, _, err = run(base, capsys)
    assert rc == 1 and "never overwritten" in err
    assert [p.read_bytes() for p in outputs(base)] == before
