"""test_cmp_score2.py -- tests of cmp_score2.py (comparison study, second round, protocol D124).

SYNTHETIC data only, built on test_cmp_score.py's synthetic tree (its helpers are imported, not changed), in pytest's
temp folders. No real label, prediction, crop or image is read; nothing is written into the project.

    PYTHONIOENCODING=utf-8 python -B -m pytest scripts/cmp728/test_cmp_score2.py -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
import cmp_score as M1  # noqa: E402
import test_cmp_score as T1  # noqa: E402  (round 1's synthetic tree; only its helper functions are used)
import cmp_score2 as M  # noqa: E402

W = T1.W
VARIANTS = T1.VARIANTS
PART1, PART2 = T1.PART1, T1.PART2
HEADS = PART1 + PART2
HP = tuple(m + "_hp" for m in HEADS)
KS = ("04", "08", "16", "32", "all")
CURVE = tuple(f"cmp3_{c}_k{k}" for c in ("real", "simreal") for k in KS)
VLMCV = ("cmp2_vlm3b_real", "cmp2_vlm3b_twin")
VLM_FT, VLM_BASE, VLM7B = "cmp1_vlm3b_gercekci", "cmp1_vlm3b_base", "vlm_qwen25vl7b"
Q = {**T1.NEW_Q, "cmp2_realtwin": 0.9, "cmp2_vlm3b_real": 0.85, "cmp2_vlm3b_twin": 0.8,
     **{m: T1.NEW_Q[m[:-3]] for m in HP}, **{m: 0.6 + 0.03 * i for i, m in enumerate(CURVE)}}
LABEL_WORDS = S.LABEL_VALUES
LABELS = {(f, c): lab for f in S.FLOORS for c, lab in T1.SITE.labels[f].items()}
SETTING = {"lr": 0.003, "epochs": 40, "dropout": 0.3}


def planted(variant: str, model: str, seed: int, q=None) -> dict:
    return T1.planted(variant, Q[model] if q is None else q, ("r2", model, seed, variant))


def real_preds(variant: str, seed: int) -> dict:
    """The cmp2_real answers of a seed, as the tree holds them (seed 0 is round 1's file)."""
    if seed == 0:
        return T1.planted(variant, T1.NEW_Q["cmp2_real"], ("new", "cmp2_real", variant))
    return planted(variant, "cmp2_real", seed)


def make_tree(base: Path, *, vlmcv: bool = True, vlmseeds: bool = True, twin0=None, twin12=None) -> Path:
    """Round 1's synthetic tree plus the round-2 files and lists. twin0: round 1's `twin` choice (seed 0);
    twin12: None (planted), "real" (cmp2_real's answers of the same seed) or a share of right answers (seeds 1, 2)."""
    T1.make_tree(base, twin=twin0)
    rels = {k: [] for k in ("seeds", "realtwin", "curve", "search", "vlmcv", "vlmseeds")}

    def add(item: str, model: str, seed: int, restricted: bool, preds_of=None) -> None:
        for v in VARIANTS:
            p = preds_of(v) if preds_of else planted(v, model, seed)
            rels[item].append(T1.put(base, f"{W}/preds_cmp/{v}/{model}_seed{seed}.csv", T1.pred_csv(model, seed, p)))
            if restricted:
                r = planted(v, model, seed, Q[model] - 0.25)
                rels[item].append(T1.put(base, f"{W}/preds_cmp_restricted/{v}/{model}_seed{seed}.csv",
                                         T1.pred_csv(model, seed, r)))

    for seed in (1, 2):
        for model in HEADS:
            preds_of = None
            if model == "cmp2_twin" and twin12 is not None:
                def preds_of(v, seed=seed):
                    return real_preds(v, seed) if twin12 == "real" else planted(v, "cmp2_twin", seed, twin12)
            add("seeds", model, seed, model in PART1, preds_of)
        if vlmseeds:
            add("vlmseeds", VLM_FT, seed, True)
    for seed in (0, 1, 2):
        add("realtwin", "cmp2_realtwin", seed, False)
        for model in CURVE:
            add("curve", model, seed, False)
        for model in HP:
            add("search", model, seed, model.startswith("cmp1_"))
    if vlmcv:
        for model in VLMCV:
            add("vlmcv", model, 0, False)
    for item, files in rels.items():
        if files:
            T1.write_list(base, f"cmp_r2_{item}.sha256", files)
    for source in ("real", "twin", "mixed", "cmp1_gercekci", "cmp1_kat1mixed"):
        T1.put(base, f"{W}/cmp/r2/search_{source}.json",
               json.dumps({"source": source, "choice": SETTING, "settings": []}).encode("utf-8"))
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
    return base / W / "scores" / "cmp_round2.json", base / W / "scores" / "cmp_round2.md"


def read_doc(base: Path) -> dict:
    return json.loads(outputs(base)[0].read_text(encoding="utf-8"))


def assert_refused(base: Path, capsys, word: str) -> None:
    rc, out, err = run(base, capsys)
    assert rc == 1 and "refused" in err and word in err, err
    assert not outputs(base)[0].exists() and not outputs(base)[1].exists()
    assert not any(w in out + err for w in LABEL_WORDS)


def drop_lines(path: Path, word: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    keep = [ln for ln in lines if word not in ln]
    path.write_text("".join(keep), encoding="utf-8", newline="")
    return len(lines) - len(keep)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """One complete run, shared by the read-only tests."""
    base = make_tree(tmp_path_factory.mktemp("full"))
    mp = pytest.MonkeyPatch()
    mp.setattr(M, "B", 300)
    try:
        assert M.main(["--root", str(base)]) == 0
    finally:
        mp.undo()
    return base, read_doc(base), outputs(base)[1].read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ constants
def test_frozen_helpers_are_reused():
    assert M.M is M1 and M.S is S
    assert M.verdict is M1.verdict and M.MARGIN == -0.05 and M.PRIMARY == ("cmp2_twin", "cmp2_real")
    assert M.FULL_PAIRS == M1.PAIRS


def test_verdict_boundary_is_not_above():
    ev = {"status": "evaluated"}
    assert M.verdict({**ev, "ci95": [-0.05, 0.2]}) == "not shown"       # exactly -0.05 is not above -0.05
    assert M.verdict({**ev, "ci95": [-0.0499, 0.2]}) == "substitute"
    assert M.verdict({"status": "not run"}) == "not evaluable"


def test_hp_pairs_are_built_by_name_replacement():
    assert M.hp_pairs((("cmp2_twin", "cmp2_real"), ("cmp1_gercekci", "plain"), (VLM_FT, VLM_BASE))) == (
        ("cmp2_twin_hp", "cmp2_real_hp"), ("cmp1_gercekci_hp", "plain"))
    assert M.HP_PAIRS == (("cmp2_twin_hp", "cmp2_real_hp"), ("cmp2_mixed_hp", "cmp2_real_hp"),
                          ("cmp2_mixed_hp", "cmp2_twin_hp"), ("cmp1_gercekci_hp", "plain"),
                          ("cmp1_gercekci_hp", "appearance"), ("cmp1_gercekci_hp", "clutter"),
                          ("cmp1_kat1mixed_hp", "cmp1_gercekci_hp"))
    assert set(M.HP_MODELS) == set(HP)


def test_expected_seeds():
    lists = {"cmp_r2_vlmseeds.sha256": {"path": "x"}, "cmp_r2_vlmcv.sha256": {"path": "x"}}
    e = M.expected_seeds(lists)
    for m in (*HEADS, "cmp2_realtwin", *CURVE, *HP, VLM_FT, "plain", "appearance", "clutter"):
        assert tuple(e[m]) == (0, 1, 2), m
    for m in (*VLMCV, VLM_BASE, VLM7B, "constant_concrete"):
        assert tuple(e[m]) == (0,), m
    assert len(e) == 3 + 2 + 5 + 1 + 10 + 5 + 2 + 2
    lists["cmp_r2_vlmseeds.sha256"] = "missing"
    assert tuple(M.expected_seeds(lists)[VLM_FT]) == (0,)


# ------------------------------------------------------------------------------------------------ the whole run
def test_run_writes_the_sections(full):
    base, doc, md = full
    assert doc["settings"]["bootstrap_b"] == 300 and doc["settings"]["bootstrap_seed"] == 0
    assert doc["warnings"] == []
    assert set(doc["variants"]) == {"noise", "zero"}
    for v in VARIANTS:
        sets = doc["variants"][v]["floor_sets"]
        assert list(sets) == ["both", "kat2", "kat1"]
        both = sets["both"]
        assert list(both["differences"]) == ["full", "vlm_cv", "hp", "exploratory"]
        assert list(both["differences"]["full"]) == [f"{a}-{b}" for a, b in M1.PAIRS]
        assert list(both["differences"]["vlm_cv"]) == ["cmp2_vlm3b_twin-cmp2_vlm3b_real"]
        assert list(both["differences"]["hp"]) == [f"{a}-{b}" for a, b in M.HP_PAIRS]
        assert list(both["differences"]["exploratory"]) == [
            *[f"cmp3_simreal_k{k}-cmp3_real_k{k}" for k in KS], "cmp2_realtwin-cmp2_real",
            f"{VLM_FT}-{VLM_BASE}", f"{VLM_FT}-{VLM7B}"]
        for section in both["differences"].values():
            assert all(d["status"] == "evaluated" for d in section.values())
        models = both["models"]
        for m in (*HEADS, "cmp2_realtwin", *CURVE, *HP, VLM_FT, "plain"):
            assert models[m]["seeds"] == [0, 1, 2] and models[m]["complete"], m
        for m in (*VLMCV, VLM_BASE, VLM7B, "constant_concrete"):
            assert models[m]["seeds"] == [0] and models[m]["status"] == "evaluated", m
        r = doc["variants"][v]["restricted"]["floor_sets"]["both"]
        assert set(r["models"]) == {"plain", "appearance", "clutter", VLM7B, *PART1, VLM_FT, VLM_BASE,
                                    "cmp1_gercekci_hp", "cmp1_kat1mixed_hp"}
        assert all(e["status"] == "evaluated" for e in r["models"].values())
        assert r["models"]["cmp1_gercekci_hp"]["seeds"] == [0, 1, 2]
        assert "cmp1_gercekci_hp-plain" in r["differences"]["restricted"]
    for word in ("registered", "robustness", "exploratory", "Full study", "VLM real against twin",
                 "Hyperparameter-searched", "Restricted decision", "learning curve", "cmp2_twin - cmp2_real",
                 "never tests"):
        assert word in md, word
    assert "not run" not in md
    assert doc["primary"]["verdict"] in ("substitute", "not shown") and f"**{doc['primary']['verdict']}**" in md
    assert doc["markdown"]["sha256"] == T1.sha(outputs(base)[1])
    paths = {e["role"]: (e["path"], e.get("list")) for e in doc["inputs"]}
    assert paths["predictions:main:noise:cmp2_twin_seed0"] == (f"{W}/preds_cmp/noise/cmp2_twin_seed0.csv",
                                                               "cmp_part2_preds.sha256")
    assert paths["predictions:main:noise:cmp2_twin_seed2"][1] == "cmp_r2_seeds.sha256"
    assert paths["predictions:restricted:zero:cmp1_kat1mixed_hp_seed1"] == (
        f"{W}/preds_cmp_restricted/zero/cmp1_kat1mixed_hp_seed1.csv", "cmp_r2_search.sha256")
    assert paths["predictions:main:zero:cmp3_simreal_kall_seed2"][1] == "cmp_r2_curve.sha256"


def test_values_are_the_scorers_seed_means(full):
    _, doc, _ = full
    runs = {("cmp2_real", s): real_preds("noise", s) for s in (0, 1, 2)}
    runs.update({("cmp2_twin", 0): T1.planted("noise", T1.NEW_Q["cmp2_twin"], ("new", "cmp2_twin", "noise")),
                 ("cmp2_twin", 1): planted("noise", "cmp2_twin", 1), ("cmp2_twin", 2): planted("noise", "cmp2_twin", 2)})
    ev = S.evaluate(T1.SITE.crops["noise"], LABELS, runs, ["Kat_1", "Kat_2"], 300, 0)
    ms = S.summarize_models(ev, {"cmp2_real": (0, 1, 2), "cmp2_twin": (0, 1, 2)})
    want = S.paired_differences(ms, [("cmp2_twin", "cmp2_real")])["cmp2_twin-cmp2_real"]
    both = doc["variants"]["noise"]["floor_sets"]["both"]
    assert both["models"]["cmp2_real"]["macro_f1_exact"] == ms.table["cmp2_real"]["macro_f1_exact"]
    assert both["models"]["cmp2_real"]["ci95"] == ms.table["cmp2_real"]["ci95"]
    got = both["differences"]["full"]["cmp2_twin-cmp2_real"]
    assert got["value_exact"] == want["value_exact"] and got["ci95"] == want["ci95"]
    assert doc["primary"]["ci95"] == want["ci95"] and doc["primary"]["difference"] == want["value"]
    assert doc["primary"]["seeds"] == {"cmp2_twin": [0, 1, 2], "cmp2_real": [0, 1, 2]}


def test_registered_vlm_pairs_use_seed_0_and_exploratory_ones_three_seeds(full):
    """D124 (b) 6: the VLM's seeds 1 and 2 are exploratory, so D121 (g)'s VLM pairs stay on seed 0."""
    _, doc, md = full
    both = doc["variants"]["noise"]["floor_sets"]["both"]
    assert both["models"][VLM_FT]["seeds"] == [0, 1, 2]
    seed0 = both["registered_seed0"][VLM_FT]
    assert seed0["seeds"] == [0] and seed0["extra_seeds"] == [1, 2]
    assert seed0["macro_f1"] == both["models"][VLM_FT]["per_seed"]["0"]
    name = f"{VLM_FT}-{VLM_BASE}"
    base_f1 = both["models"][VLM_BASE]["macro_f1"]
    assert both["differences"]["full"][name]["value"] == pytest.approx(seed0["macro_f1"] - base_f1)
    assert both["differences"]["exploratory"][name]["value"] == pytest.approx(both["models"][VLM_FT]["macro_f1"]
                                                                              - base_f1)
    assert both["differences"]["full"][name]["value"] != both["differences"]["exploratory"][name]["value"]
    assert "seed 0" in md


def test_verdict_is_read_on_the_three_seed_means(tmp_path, capsys):
    """Seed 0 alone would give "substitute" (the twin equals the real head there); seeds 1 and 2 are far worse."""
    base = make_tree(tmp_path, twin0="real", twin12=0.2)
    rc, out, err = run(base, capsys)
    assert rc == 0, err
    assert not any(w in out + err for w in LABEL_WORDS)
    doc = read_doc(base)
    both = doc["variants"]["noise"]["floor_sets"]["both"]
    assert both["runs"]["cmp2_twin_seed0"]["macro_f1_exact"] == both["runs"]["cmp2_real_seed0"]["macro_f1_exact"]
    assert doc["primary"]["verdict"] == "not shown" and doc["primary"]["ci95"][0] <= -0.05
    assert doc["primary"]["variant"] == "noise" and doc["primary"]["floor_set"] == "both"
    assert "cmp2_twin - cmp2_real: not shown" in out
    assert "**not shown**" in outputs(base)[1].read_text(encoding="utf-8")


def test_verdict_substitute_when_twin_equals_real_on_every_seed(tmp_path, capsys):
    base = make_tree(tmp_path, twin0="real", twin12="real")
    rc, out, err = run(base, capsys)
    assert rc == 0, err
    doc = read_doc(base)
    assert doc["primary"]["verdict"] == "substitute" and doc["primary"]["ci95"] == [0.0, 0.0]
    assert doc["sensitivity_zero"]["verdict"] == "substitute"
    assert "cmp2_twin - cmp2_real: substitute" in out


# ------------------------------------------------------------------------------------------------ the .md's tables
def md_sections(md: str, variant: str) -> dict:
    """{section number: its lines} of one variant's part of the .md."""
    part = md.split(f"## Variant {variant} ", 1)[1].split("\n## ", 1)[0]
    return {int(block.split(".", 1)[0]): block.splitlines() for block in part.split("\n### ")[1:]}


def table_rows(lines: list, kind: str) -> list:
    """The body rows of a section's model tables ("model") or difference tables ("difference"), in order."""
    def is_kind(first: str) -> bool:
        return " - " in first if kind == "difference" else first in M.ALL_MODELS
    return [ln for ln in lines if ln.startswith("| ") and is_kind(ln.split("|")[1].strip())]


def ci(c) -> str:
    return f"{c[0]:.3f} to {c[1]:.3f}"


def model_row(sets: dict, m: str, seed0: bool = False, not_run: bool = False) -> str:
    """The row the .md must hold, written from the JSON (seed0: the registered seed-0 reading of the model)."""
    def cell(fs: str) -> str:
        e = sets[fs]["registered_seed0"][m] if seed0 else sets[fs]["models"][m]
        if not_run or e.get("status") != "evaluated":
            return "not run" if not_run else e["status"]
        return f"{e['macro_f1']:.3f} ({ci(e['ci95'])})"
    seeds = ", ".join(map(str, sets["both"]["models"][m].get("seeds", []))) or "-"
    seeds = "-" if not_run else "seed 0 (as registered)" if seed0 else seeds
    return f"| {m} | {seeds} | {cell('both')} | {cell('kat2')} | {cell('kat1')} |"


def diff_row(sets: dict, section: str, pair: tuple) -> str:
    """The row the .md must hold for a pair, written from the JSON's section of that name."""
    name = f"{pair[0]}-{pair[1]}"

    def short(fs: str) -> str:
        d = sets[fs]["differences"][section][name]
        return d["status"] if d["status"] != "evaluated" else f"{d['value']:+.3f} ({ci(d['ci95'])})"
    d = sets["both"]["differences"][section][name]
    if d["status"] == "evaluated":
        share = d["share_draws_le_0"]
        mid = f"{d['value']:+.3f} | {ci(d['ci95'])} | {'n/a' if share is None else format(share, '.3f')}"
    else:
        mid = f"{d['status']} | n/a | n/a"
    return f"| {pair[0]} - {pair[1]} | {mid} | {short('kat2')} | {short('kat1')} |"


EXPLORATORY = (*[(f"cmp3_simreal_k{k}", f"cmp3_real_k{k}") for k in KS], ("cmp2_realtwin", "cmp2_real"),
               (VLM_FT, VLM_BASE), (VLM_FT, VLM7B))
FULL_MODELS = ("plain", "appearance", "clutter", VLM7B, "constant_concrete", *HEADS, VLM_FT, VLM_BASE)
SECTION4_MODELS = (*CURVE, "cmp2_realtwin", "cmp2_real", VLM_FT, VLM_BASE, VLM7B)
RESTRICTED_MODELS = ("plain", "appearance", "clutter", VLM7B, *PART1, VLM_FT, VLM_BASE, "cmp1_gercekci_hp",
                     "cmp1_kat1mixed_hp")


@pytest.mark.parametrize("variant", VARIANTS)
def test_md_tables_hold_each_sections_models_and_differences(full, variant):
    """Every model and difference table of the .md, row by row, against the JSON's section of the same name."""
    _, doc, md = full
    v = doc["variants"][variant]
    sets, rsets = v["floor_sets"], v["restricted"]["floor_sets"]
    sec = md_sections(md, variant)
    assert sorted(sec) == [1, 2, 3, 4, 5]
    restricted_pairs = [tuple(n.split("-", 1)) for n in rsets["both"]["differences"]["restricted"]]
    assert ("cmp1_gercekci_hp", "plain") in restricted_pairs and (VLM_FT, VLM_BASE) in restricted_pairs
    want = {1: ([model_row(sets, m, seed0=m == VLM_FT) for m in FULL_MODELS],
                [diff_row(sets, "full", p) for p in M1.PAIRS]),
            2: ([model_row(sets, m) for m in VLMCV],
                [diff_row(sets, "vlm_cv", ("cmp2_vlm3b_twin", "cmp2_vlm3b_real"))]),
            3: ([model_row(sets, m) for m in HP], [diff_row(sets, "hp", p) for p in M.HP_PAIRS]),
            4: ([model_row(sets, m) for m in SECTION4_MODELS], [diff_row(sets, "exploratory", p) for p in EXPLORATORY]),
            5: ([model_row(rsets, m) for m in RESTRICTED_MODELS],
                [diff_row(rsets, "restricted", p) for p in restricted_pairs])}
    for n, (models, diffs) in want.items():
        assert sorted(table_rows(sec[n], "model")) == sorted(models), n
        assert table_rows(sec[n], "difference") == diffs, n
    # the sections differ where they must: seed 0 against three seeds, the hp heads against the first ones
    assert model_row(sets, VLM_FT, seed0=True) != model_row(sets, VLM_FT)
    assert model_row(sets, VLM_FT) in sec[4] and model_row(sets, VLM_FT) not in sec[1]
    assert not set(want[3][1]) & set(want[1][1])
    assert diff_row(sets, "full", (VLM_FT, VLM_BASE)) != diff_row(sets, "exploratory", (VLM_FT, VLM_BASE))
    for n, word in ((1, "registered (D121 (g), D124 (a) 1)"), (2, "registered secondary"), (3, "robustness"),
                    (4, "never tests"), (5, "descriptive")):
        assert word in sec[n][0], n


# ------------------------------------------------------------------------------------------------ curve, search
def test_curve_table(full):
    _, doc, md = full
    for v in VARIANTS:
        sets = doc["variants"][v]["floor_sets"]
        rows = doc["variants"][v]["learning_curve"]
        assert [r["k"] for r in rows] == ["4", "8", "16", "32", "all"]
        for r, k in zip(rows, KS):
            for cond in ("real", "simreal"):
                for fs in ("both", "kat2"):
                    assert r[cond][fs] == sets[fs]["models"][f"cmp3_{cond}_k{k}"]["macro_f1"]
    row = doc["variants"]["noise"]["learning_curve"][2]
    line = (f"| 16 | {row['real']['both']:.3f} | {row['simreal']['both']:.3f} | {row['real']['kat2']:.3f} | "
            f"{row['simreal']['kat2']:.3f} |")
    assert line in md
    assert "| k | real, both floors | simreal, both floors | real, Kat_2 | simreal, Kat_2 |" in md


def test_search_settings_are_read_and_shown(full):
    base, doc, md = full
    rec = doc["search"]
    assert [r["path"] for r in rec] == sorted(f"{W}/cmp/r2/search_{s}.json"
                                              for s in ("real", "twin", "mixed", "cmp1_gercekci", "cmp1_kat1mixed"))
    for r in rec:
        assert r["chosen"] == SETTING and r["sha256"] == T1.sha(base / r["path"])
    assert "search_twin.json" in md and '"epochs": 40' in md


def test_missing_search_records_are_a_warning(tmp_path, capsys):
    base = make_tree(tmp_path)
    for p in (base / W / "cmp" / "r2").glob("search_*.json"):
        p.unlink()
    rc, out, err = run(base, capsys)
    assert rc == 0, err
    doc = read_doc(base)
    assert doc["search"] == [] and len(doc["warnings"]) == 1 and "search" in doc["warnings"][0]
    assert "warnings: 1" in out


# ------------------------------------------------------------------------------------------------ optional lists
def test_optional_lists_missing_are_not_run(tmp_path, capsys):
    base = make_tree(tmp_path, vlmcv=False, vlmseeds=False)
    rc, _, err = run(base, capsys)
    assert rc == 0, err
    doc = read_doc(base)
    assert doc["hash_lists"]["cmp_r2_vlmcv.sha256"] == "missing"
    assert doc["hash_lists"]["cmp_r2_vlmseeds.sha256"] == "missing"
    for v in VARIANTS:
        both = doc["variants"][v]["floor_sets"]["both"]
        for m in VLMCV:
            assert both["models"][m]["status"] == "not run"
        assert both["differences"]["vlm_cv"]["cmp2_vlm3b_twin-cmp2_vlm3b_real"]["status"] == "not run"
        assert both["models"][VLM_FT]["seeds"] == [0] and both["models"][VLM_FT]["complete"]
        assert both["registered_seed0"] == {}
        assert both["differences"]["full"]["cmp2_twin-cmp2_real"]["status"] == "evaluated"
        for other in (VLM_BASE, VLM7B):
            assert both["differences"]["exploratory"][f"{VLM_FT}-{other}"] == {"status": "not run"}
    assert doc["models"][VLM_FT]["expected_seeds"] == [0]
    md = outputs(base)[1].read_text(encoding="utf-8")
    assert "not run" in md and "cmp_r2_vlmcv.sha256" in md and "cmp_r2_vlmseeds.sha256" in md


def test_vlmseeds_missing_leaves_the_exploratory_vlm_reading_not_run(tmp_path, capsys):
    """Section 4's VLM fine-tune is the 3-seed one; without seeds 1 and 2 it is "not run", not seed 0 repeated."""
    base = make_tree(tmp_path, vlmseeds=False)
    rc, _, err = run(base, capsys)
    assert rc == 0, err
    doc, md = read_doc(base), outputs(base)[1].read_text(encoding="utf-8")
    for v in VARIANTS:
        sets = doc["variants"][v]["floor_sets"]
        for fs in ("both", "kat2", "kat1"):
            d = sets[fs]["differences"]
            for other in (VLM_BASE, VLM7B):
                assert d["exploratory"][f"{VLM_FT}-{other}"] == {"status": "not run"}
                assert d["full"][f"{VLM_FT}-{other}"]["status"] == "evaluated"      # registered, seed 0
            assert d["exploratory"]["cmp2_realtwin-cmp2_real"]["status"] == "evaluated"
            assert d["exploratory"]["cmp3_simreal_k16-cmp3_real_k16"]["status"] == "evaluated"
            assert d["vlm_cv"]["cmp2_vlm3b_twin-cmp2_vlm3b_real"]["status"] == "evaluated"
        r = doc["variants"][v]["restricted"]["floor_sets"]["both"]
        assert r["models"][VLM_FT]["seeds"] == [0]
        assert r["differences"]["restricted"][f"{VLM_FT}-{VLM_BASE}"]["status"] == "evaluated"
        sec = md_sections(md, v)
        assert table_rows(sec[4], "difference")[-2:] == [
            f"| {VLM_FT} - {VLM_BASE} | not run | n/a | n/a | not run | not run |",
            f"| {VLM_FT} - {VLM7B} | not run | n/a | n/a | not run | not run |"]
        assert table_rows(sec[4], "difference") == [diff_row(sets, "exploratory", p) for p in EXPLORATORY]
        assert sorted(table_rows(sec[4], "model")) == sorted(model_row(sets, m, not_run=m == VLM_FT)
                                                             for m in SECTION4_MODELS)
        assert f"| {VLM_FT} | - | not run | not run | not run |" in sec[4]
        assert sorted(table_rows(sec[1], "model")) == sorted(model_row(sets, m) for m in FULL_MODELS)
        assert table_rows(sec[1], "difference") == [diff_row(sets, "full", p) for p in M1.PAIRS]
        assert "not run" not in "\n".join(sec[1] + sec[2] + sec[3] + sec[5])
    assert "with all its seeds" not in md and "its seeds 1 and 2 are exploratory" not in md
    assert not any("seeds 1 and 2 are exploratory" in n for n in doc["notes"])
    assert any("cmp_r2_vlmseeds.sha256" in n and "not run" in n for n in doc["notes"])
    head = md.split("## Primary verdict", 1)[0]
    assert [ln for ln in head.splitlines() if ln.startswith("- ")] == [
        "- cmp_r2_vlmseeds.sha256 is absent: seeds 1 and 2 of cmp1_vlm3b_gercekci are \"not run\", and so is its "
        "3-seed reading in section 4."]


def test_an_optional_list_that_exists_must_be_complete(tmp_path, capsys):
    base = make_tree(tmp_path)
    assert drop_lines(base / W / "freeze" / "cmp_r2_vlmseeds.sha256", "preds_cmp_restricted/zero") == 2
    assert_refused(base, capsys, "cmp_r2_vlmseeds.sha256")


# ------------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize("rel", [f"{W}/preds_cmp/noise/cmp2_twin_seed1.csv",
                                 f"{W}/preds_cmp_restricted/zero/cmp1_gercekci_seed2.csv",
                                 f"{W}/preds_cmp/zero/cmp2_realtwin_seed0.csv",
                                 f"{W}/preds_cmp/noise/cmp3_simreal_k08_seed2.csv",
                                 f"{W}/preds_cmp_restricted/noise/cmp1_kat1mixed_hp_seed0.csv",
                                 f"{W}/preds_cmp/zero/cmp2_vlm3b_twin_seed0.csv",
                                 f"{W}/preds_cmp/noise/cmp1_vlm3b_gercekci_seed1.csv",
                                 f"{W}/preds_cmp/noise/cmp2_real_seed0.csv",
                                 f"{W}/preds/noise/clutter_seed1.csv"])
def test_refuses_a_hash_mismatch(tmp_path, capsys, rel):
    base = make_tree(tmp_path)
    path = base / rel
    path.write_bytes(path.read_bytes() + b"\n")           # another byte, still parseable
    assert_refused(base, capsys, "differs")


@pytest.mark.parametrize("name", ["cmp_r2_seeds.sha256", "cmp_r2_realtwin.sha256", "cmp_r2_curve.sha256",
                                  "cmp_r2_search.sha256", "cmp_part2_preds.sha256", "step5_preds.sha256"])
def test_refuses_a_missing_required_list(tmp_path, capsys, name):
    base = make_tree(tmp_path)
    (base / W / "freeze" / name).unlink()
    assert_refused(base, capsys, name)


@pytest.mark.parametrize("name, word", [("cmp_r2_seeds.sha256", "preds_cmp/noise/cmp2_mixed_seed2"),
                                        ("cmp_r2_seeds.sha256", "preds_cmp_restricted/zero/cmp1_kat1mixed_seed1"),
                                        ("cmp_r2_curve.sha256", "preds_cmp/zero/cmp3_real_kall_seed0"),
                                        ("cmp_r2_search.sha256", "preds_cmp_restricted/noise/cmp1_gercekci_hp_seed2")])
def test_refuses_a_required_list_without_an_expected_file(tmp_path, capsys, name, word):
    base = make_tree(tmp_path)
    assert drop_lines(base / W / "freeze" / name, word) == 1
    assert_refused(base, capsys, word.rsplit("/", 1)[1])


def test_refuses_a_listed_file_that_is_missing(tmp_path, capsys):
    base = make_tree(tmp_path)
    (base / W / "preds_cmp" / "zero" / "cmp2_twin_hp_seed1.csv").unlink()
    assert_refused(base, capsys, "cmp2_twin_hp_seed1")


def test_warns_about_a_list_line_it_does_not_expect(tmp_path, capsys):
    base = make_tree(tmp_path)
    odd = f"{W}/preds_cmp/noise/cmp2_real_seed7.csv"       # the file does not exist: it must never be opened
    lst = base / W / "freeze" / "cmp_r2_seeds.sha256"
    lst.write_text(lst.read_text(encoding="utf-8") + f"{'0' * 64} *{odd}\n", encoding="utf-8", newline="")
    rc, out, err = run(base, capsys)
    assert rc == 0, err
    doc = read_doc(base)
    assert len(doc["warnings"]) == 1 and odd in doc["warnings"][0] and "cmp_r2_seeds.sha256" in doc["warnings"][0]
    assert not any(e["path"] == odd for e in doc["inputs"])
    assert "warnings: 1" in out


def test_refuses_a_scorer_that_is_not_the_frozen_one(tmp_path, capsys):
    base = make_tree(tmp_path)
    T1.put(base, f"{W}/freeze/step1_code.sha256", f"# synthetic\n{'0' * 64} *scripts/cmp728/score.py\n".encode())
    assert_refused(base, capsys, "frozen")
    assert M1.FROZEN_SCORER_SHA256 == T1.sha(HERE / "score.py")


def test_refuses_missing_labels(tmp_path, capsys):
    base = make_tree(tmp_path)
    (base / W / "labels" / "user_kat12" / "user_labels_pass1.json").unlink()
    assert_refused(base, capsys, "user_labels_pass1.json")


# ------------------------------------------------------------------------------------------------ never overwrite
@pytest.mark.parametrize("name", ["cmp_round2.json", "cmp_round2.md"])
def test_refuses_an_existing_output(tmp_path, capsys, name):
    base = make_tree(tmp_path)
    old = base / W / "scores" / name
    old.parent.mkdir(parents=True)
    old.write_bytes(b"earlier result\n")
    rc, _, err = run(base, capsys)
    assert rc == 1 and "never overwritten" in err
    assert old.read_bytes() == b"earlier result\n"
    assert sorted(p.name for p in old.parent.iterdir()) == [name]


def test_second_run_does_not_overwrite(full, capsys):
    base, _, _ = full
    before = [p.read_bytes() for p in outputs(base)]
    rc, _, err = run(base, capsys)
    assert rc == 1 and "never overwritten" in err
    assert [p.read_bytes() for p in outputs(base)] == before


def test_round1_outputs_are_not_touched(full):
    base, _, _ = full
    assert sorted(p.name for p in (base / W / "scores").iterdir()) == ["cmp_round2.json", "cmp_round2.md"]
