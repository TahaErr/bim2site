"""test_cmp_score.py -- tests of cmp_score.py (comparison study, first round, protocol D121 (f), (g)).

SYNTHETIC data only: labels, tour statuses, crops and predictions are made here on the real sheet_k13 floor-column ids
(plan geometry only), in pytest's temp folders. No real label, prediction, crop or image is read; nothing is written
into the project.

    PYTHONIOENCODING=utf-8 python -B -m pytest scripts/cmp728/test_cmp_score.py -q -p no:cacheprovider
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
import cmp_score as M  # noqa: E402

EXPECTED_COLS = S.expected_columns(list(S.FLOORS))
VARIANTS = ("noise", "zero")
TOURS = ("0", "1", "2")
N_COL = 10
KAT2_CYCLE = ("formwork", "concrete", "concrete", "formwork", "mixed_unclear", "concrete", "formwork", "concrete",
              "starter_bars", "concrete")
W = "work/out/cmp728"
REG_Q = {"plain": 0.5, "appearance": 0.8, "clutter": 0.6, "vlm_qwen25vl7b": 0.9}
NEW_Q = {"cmp1_gercekci": 0.7, "cmp1_kat1mixed": 0.75, "cmp2_real": 0.9, "cmp2_twin": 0.85, "cmp2_mixed": 0.8,
         "cmp1_vlm3b_gercekci": 0.8, "cmp1_vlm3b_base": 0.6}
PART1 = ("cmp1_gercekci", "cmp1_kat1mixed")
PART2 = ("cmp2_real", "cmp2_twin", "cmp2_mixed")
VLMS = ("cmp1_vlm3b_gercekci", "cmp1_vlm3b_base")
LABEL_WORDS = S.LABEL_VALUES


def sha(x) -> str:
    return hashlib.sha256(x if isinstance(x, bytes) else Path(x).read_bytes()).hexdigest()


class Site:
    def __init__(self):
        self.cols = {f: list(EXPECTED_COLS[f][:N_COL]) for f in S.FLOORS}
        self.labels = {"Kat_1": {c: "concrete" for c in self.cols["Kat_1"]},
                       "Kat_2": {c: KAT2_CYCLE[j % len(KAT2_CYCLE)] for j, c in enumerate(self.cols["Kat_2"])}}
        self.status = [(f, t, c, "captured" if c in self.cols[f] else "unreachable")
                       for f in S.FLOORS for t in TOURS for c in EXPECTED_COLS[f]]
        self.crops = {v: [S.Crop(f"{v}_{c}_tour{t}", f, t, c, v) for f in S.FLOORS for t in TOURS
                          for c in self.cols[f]] for v in VARIANTS}

    def truth(self, crop) -> str:
        label = self.labels[crop.floor][crop.column_id]
        return label if label in S.CLASSES else "concrete"


SITE = Site()


def planted(variant: str, p_correct: float, key) -> dict:
    rng = np.random.default_rng(zlib.crc32("|".join(map(str, key)).encode()))
    out = {}
    for c in SITE.crops[variant]:
        t = SITE.truth(c)
        out[c.crop_id] = t if rng.random() < p_correct else ("formwork" if t == "concrete" else "concrete")
    return out


def pred_csv(model: str, seed: int, preds: dict) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(S.PRED_FIELDS)
    for cid, p in preds.items():
        w.writerow([cid, model, seed, p, 0.1, 0.1, 0.8])
    return buf.getvalue().encode("utf-8")


def put(base: Path, rel: str, data: bytes) -> str:
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return rel


def write_list(base: Path, name: str, rels) -> None:
    lines = ["# synthetic list"] + [f"{sha(base / r)} *{r}" for r in rels]
    put(base, f"{W}/freeze/{name}", ("\n".join(lines) + "\n").encode("utf-8"))


def twin_preds(variant: str, spec, kat1=None) -> dict:
    """The cmp2_twin answers. spec: None (planted), "real" (the cmp2_real answers) or a share of right answers;
    kat1: the same choice for the Kat_1 crops alone (None = as spec)."""
    def of(s) -> dict:
        if s is None:
            return planted(variant, NEW_Q["cmp2_twin"], ("new", "cmp2_twin", variant))
        if s == "real":
            return planted(variant, NEW_Q["cmp2_real"], ("new", "cmp2_real", variant))
        return planted(variant, s, ("new", "cmp2_twin", variant, "q"))

    out = dict(of(spec))
    if kat1 is not None:
        other = of(kat1)
        out.update({c.crop_id: other[c.crop_id] for c in SITE.crops[variant] if c.floor == "Kat_1"})
    return out


def restricted_planted(variant: str, model: str, seed: int) -> dict:
    """The restricted-folder answers of a model: other answers than its main file's, so the two tables differ."""
    q = {**REG_Q, **NEW_Q}[model] - 0.25
    return planted(variant, q, ("restricted", model, seed, variant))


def make_tree(base: Path, *, vlm: bool = True, twin=None, twin_kat1=None) -> Path:
    """A synthetic project tree. twin, twin_kat1: see twin_preds; twin may be a dict {variant: choice}."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(S.MANIFEST_FIELDS)
    for v in VARIANTS:
        for c in SITE.crops[v]:
            w.writerow([c.crop_id, v, c.floor, c.tour, c.column_id, "item", "frame.jpg", "frames/frame.jpg", 0, 0, 0,
                        0, 0, 576, 768, f"crops/{c.crop_id}.jpg", "0" * 64])
    put(base, f"{W}/real/crops_manifest.csv", buf.getvalue().encode("utf-8"))
    tours = {"items": [{"floor": f, "tour": t, "column_id": c, "status": st} for f, t, c, st in SITE.status]}
    put(base, f"{W}/real/tours_score.json", json.dumps(tours).encode("utf-8"))
    items = [{"floor": f, "column_id": c, "label": SITE.labels[f][c], "time": "2026-11-29T18:00:00.000Z"}
             for f in S.FLOORS for c in SITE.cols[f]]
    put(base, f"{W}/labels/user_kat12/user_labels_pass1.json",
        json.dumps({"labeler": "user", "pass": 1, "items": items}).encode("utf-8"))
    rels = {"step5": [], "restricted": [], "part1": [], "part2": [], "vlm": []}
    for v in VARIANTS:
        for model, q in REG_Q.items():
            for s in ((0,) if model == "vlm_qwen25vl7b" else (0, 1, 2)):
                p = planted(v, q, ("reg", model, s, v))
                rels["step5"].append(put(base, f"{W}/preds/{v}/{model}_seed{s}.csv", pred_csv(model, s, p)))
                rels["restricted"].append(put(base, f"{W}/preds_restricted/{v}/{model}_seed{s}.csv",
                                              pred_csv(model, s, restricted_planted(v, model, s))))
        for model, q in NEW_Q.items():
            if model in VLMS and not vlm:
                continue
            p = planted(v, q, ("new", model, v))
            if model == "cmp2_twin":
                p = twin_preds(v, twin[v] if isinstance(twin, dict) else twin, twin_kat1)
            key = "part2" if model in PART2 else "vlm" if model in VLMS else "part1"
            rels[key].append(put(base, f"{W}/preds_cmp/{v}/{model}_seed0.csv", pred_csv(model, 0, p)))
            if model not in PART2:
                rels[key].append(put(base, f"{W}/preds_cmp_restricted/{v}/{model}_seed0.csv",
                                     pred_csv(model, 0, restricted_planted(v, model, 0))))
    write_list(base, "step5_preds.sha256", rels["step5"])
    write_list(base, "after_fact_kat1.sha256", rels["restricted"])
    write_list(base, "cmp_part1_preds.sha256", rels["part1"])
    write_list(base, "cmp_part2_preds.sha256", rels["part2"])
    if vlm:
        write_list(base, "cmp_vlm_preds.sha256", rels["vlm"])
    put(base, f"{W}/freeze/step1_code.sha256",
        f"# synthetic\n{sha(HERE / 'score.py')} *scripts/cmp728/score.py\n".encode("utf-8"))
    return base


@pytest.fixture(autouse=True)
def small_b(monkeypatch):
    assert (M.B, M.SEED) == (10000, 0)                    # the registered values
    monkeypatch.setattr(M, "B", 400)                      # fewer draws, for speed only


def run(base: Path, capsys) -> tuple[int, str, str]:
    rc = M.main(["--root", str(base)])
    got = capsys.readouterr()
    return rc, got.out, got.err


def outputs(base: Path) -> tuple[Path, Path]:
    return base / W / "scores" / "cmp_round1.json", base / W / "scores" / "cmp_round1.md"


def read_doc(base: Path) -> dict:
    return json.loads(outputs(base)[0].read_text(encoding="utf-8"))


def assert_refused(base: Path, capsys, word: str) -> None:
    rc, out, err = run(base, capsys)
    assert rc == 1 and "refused" in err and word in err, err
    assert not outputs(base)[0].exists() and not outputs(base)[1].exists()
    assert not any(w in out + err for w in LABEL_WORDS)


# ------------------------------------------------------------------------------------------------ the whole run
def test_run_writes_both_variants_and_floor_sets(tmp_path, capsys):
    base = make_tree(tmp_path)
    rc, out, err = run(base, capsys)
    assert rc == 0, err
    assert not any(w in out + err for w in LABEL_WORDS)   # nothing of the labels is printed
    doc = read_doc(base)
    assert doc["settings"]["bootstrap_b"] == 400 and doc["settings"]["bootstrap_seed"] == 0
    assert set(doc["variants"]) == {"noise", "zero"}
    for v in VARIANTS:
        sets = doc["variants"][v]["floor_sets"]
        assert list(sets) == ["both", "kat2", "kat1"]
        assert sets["both"]["floors"] == ["Kat_1", "Kat_2"] and sets["kat2"]["floors"] == ["Kat_2"]
        assert sets["kat1"]["floors"] == ["Kat_1"]
        assert list(doc["variants"][v]["restricted"]["floor_sets"]) == ["both", "kat2", "kat1"]
    # the numbers are score.py's own
    labels = {(f, c): lab for f in S.FLOORS for c, lab in SITE.labels[f].items()}
    preds = planted("noise", NEW_Q["cmp2_real"], ("new", "cmp2_real", "noise"))
    ev = S.evaluate(SITE.crops["noise"], labels, {("cmp2_real", 0): preds}, ["Kat_1", "Kat_2"], 400, 0)
    entry = doc["variants"]["noise"]["floor_sets"]["both"]["models"]["cmp2_real"]
    assert entry["macro_f1_exact"] == str(ev.runs[("cmp2_real", 0)]["macro_f1"])
    assert entry["ci95"] == S.percentile_interval(ev.draws[("cmp2_real", 0)])
    assert "confusion_sum" in entry and "per_class_pooled" in entry
    # the constant baseline is the scorer's own run
    assert doc["variants"]["noise"]["floor_sets"]["both"]["models"]["constant_concrete"]["status"] == "evaluated"
    # the restricted runs are scored under their own model names, next to the registered restricted ones
    r = doc["variants"]["noise"]["restricted"]["floor_sets"]["both"]["models"]
    assert {"plain", "appearance", "clutter", "vlm_qwen25vl7b", *PART1, *VLMS} == set(r)
    assert not any(m in r for m in PART2)
    assert all(r[m]["status"] == "evaluated" for m in r)
    md = outputs(base)[1].read_text(encoding="utf-8")
    assert "preliminary, one seed" in md and "cmp2_twin - cmp2_real" in md
    assert doc["primary"]["verdict"] in ("substitute", "not shown") and doc["primary"]["verdict"] in md
    assert doc["markdown"]["sha256"] == sha(outputs(base)[1])
    assert doc["warnings"] == [] and "warnings: 0" in out


def test_main_and_restricted_tables_read_their_own_folders(tmp_path, capsys):
    base = make_tree(tmp_path)
    assert run(base, capsys)[0] == 0
    doc = read_doc(base)
    labels = {(f, c): lab for f in S.FLOORS for c, lab in SITE.labels[f].items()}
    paths = {e["role"]: e["path"] for e in doc["inputs"]}
    for v in VARIANTS:
        for model, key, folders in (("plain", ("reg", "plain", 0, v), ("preds", "preds_restricted")),
                                    ("cmp1_gercekci", ("new", "cmp1_gercekci", v),
                                     ("preds_cmp", "preds_cmp_restricted"))):
            q = {**REG_Q, **NEW_Q}[model]
            runs = {("main", 0): planted(v, q, key), ("restricted", 0): restricted_planted(v, model, 0)}
            ev = S.evaluate(SITE.crops[v], labels, runs, ["Kat_1", "Kat_2"], 400, 0)
            want = {kind: str(ev.runs[(kind, 0)]["macro_f1"]) for kind in ("main", "restricted")}
            assert want["main"] != want["restricted"]     # else this test could not tell the folders apart
            got_main = doc["variants"][v]["floor_sets"]["both"]["runs"][f"{model}_seed0"]
            got_restricted = doc["variants"][v]["restricted"]["floor_sets"]["both"]["runs"][f"{model}_seed0"]
            assert got_main["macro_f1_exact"] == want["main"], (v, model)
            assert got_restricted["macro_f1_exact"] == want["restricted"], (v, model)
            assert paths[f"predictions:main:{v}:{model}_seed0"] == f"{W}/{folders[0]}/{v}/{model}_seed0.csv"
            assert paths[f"predictions:restricted:{v}:{model}_seed0"] == f"{W}/{folders[1]}/{v}/{model}_seed0.csv"


def test_expected_seeds_per_model(tmp_path, capsys):
    assert {m: tuple(M.EXPECTED[m]) for m in ("plain", "appearance", "clutter")} == dict.fromkeys(
        ("plain", "appearance", "clutter"), (0, 1, 2))
    for m in ("vlm_qwen25vl7b", "constant_concrete", *NEW_Q):
        assert tuple(M.EXPECTED[m]) == (0,), m
    assert set(M.NEW_MODELS) == set(NEW_Q)
    base = make_tree(tmp_path)
    assert run(base, capsys)[0] == 0
    doc = read_doc(base)
    models = doc["variants"]["noise"]["floor_sets"]["both"]["models"]
    for m in ("plain", "appearance", "clutter"):
        assert models[m]["seeds"] == [0, 1, 2] and models[m]["complete"] and "note" not in models[m]
    for m in NEW_Q:
        assert models[m]["seeds"] == [0] and models[m]["complete"]
        assert models[m]["note"] == "preliminary, one seed"
    assert models["vlm_qwen25vl7b"]["seeds"] == [0]


def test_pairs_are_the_registered_ones():
    assert tuple(M.PAIRS) == (("cmp2_twin", "cmp2_real"), ("cmp2_mixed", "cmp2_real"), ("cmp2_mixed", "cmp2_twin"),
                              ("cmp1_gercekci", "plain"), ("cmp1_gercekci", "appearance"),
                              ("cmp1_gercekci", "clutter"), ("cmp1_kat1mixed", "cmp1_gercekci"),
                              ("cmp1_vlm3b_gercekci", "cmp1_vlm3b_base"), ("cmp1_vlm3b_gercekci", "vlm_qwen25vl7b"))
    assert M.PRIMARY == ("cmp2_twin", "cmp2_real") and M.MARGIN == -0.05


# ------------------------------------------------------------------------------------------------ verdict
def test_verdict_boundary_is_not_above():
    ev = {"status": "evaluated"}
    assert M.verdict({**ev, "ci95": [-0.05, 0.2]}) == "not shown"       # exactly -0.05 is not above -0.05
    assert M.verdict({**ev, "ci95": [-0.0499, 0.2]}) == "substitute"
    assert M.verdict({**ev, "ci95": [0.0, 0.0]}) == "substitute"
    assert M.verdict({**ev, "ci95": [-0.3, 0.4]}) == "not shown"
    assert M.verdict({"status": "not evaluable", "reason": "x"}) == "not evaluable"
    assert M.verdict({"status": "not run"}) == "not evaluable"


def test_verdict_substitute_when_twin_equals_real(tmp_path, capsys):
    base = make_tree(tmp_path, twin="real")
    rc, out, _ = run(base, capsys)
    assert rc == 0 and "substitute" in out
    doc = read_doc(base)
    d = doc["variants"]["noise"]["floor_sets"]["both"]["differences"]["cmp2_twin-cmp2_real"]
    assert d["value"] == 0 and d["ci95"] == [0.0, 0.0]
    assert doc["primary"]["verdict"] == "substitute" and doc["primary"]["variant"] == "noise"
    assert doc["primary"]["floor_set"] == "both" and doc["primary"]["ci95"] == [0.0, 0.0]
    assert doc["sensitivity_zero"]["verdict"] == "substitute"


def test_verdict_not_shown_when_twin_is_worse(tmp_path, capsys):
    base = make_tree(tmp_path, twin=0.3)
    rc, out, _ = run(base, capsys)
    assert rc == 0 and "not shown" in out
    doc = read_doc(base)
    assert doc["primary"]["verdict"] == "not shown" and doc["primary"]["ci95"][0] <= -0.05
    assert "not shown" in outputs(base)[1].read_text(encoding="utf-8")


@pytest.mark.parametrize("noise, zero, primary, sensitivity", [(0.3, "real", "not shown", "substitute"),
                                                               ("real", 0.3, "substitute", "not shown")])
def test_primary_verdict_is_the_noise_variant(tmp_path, capsys, noise, zero, primary, sensitivity):
    base = make_tree(tmp_path, twin={"noise": noise, "zero": zero})
    rc, out, _ = run(base, capsys)
    assert rc == 0
    doc = read_doc(base)
    assert doc["primary"]["verdict"] == primary and doc["primary"]["variant"] == "noise"
    assert doc["sensitivity_zero"]["verdict"] == sensitivity and doc["sensitivity_zero"]["variant"] == "zero"
    for variant, reading in (("noise", doc["primary"]), ("zero", doc["sensitivity_zero"])):
        d = doc["variants"][variant]["floor_sets"]["both"]["differences"]["cmp2_twin-cmp2_real"]
        assert reading["ci95"] == d["ci95"] and reading["difference"] == d["value"]
    assert f"cmp2_twin - cmp2_real: {primary} (preliminary, one seed); zero: {sensitivity}" in out
    md = outputs(base)[1].read_text(encoding="utf-8")
    assert f"**{primary}**" in md and f"**{sensitivity}**" not in md   # the .md's bold verdict is the primary one


@pytest.mark.parametrize("twin, twin_kat1, other", [("real", 0.0, "kat2"), (0.3, "real", "kat1")])
def test_primary_verdict_is_both_floors(tmp_path, capsys, twin, twin_kat1, other):
    """The twin equals the real head on one floor and is worse on the other: that floor alone would not give the
    both-floors verdict."""
    base = make_tree(tmp_path, twin=twin, twin_kat1=twin_kat1)
    rc, out, _ = run(base, capsys)
    assert rc == 0
    doc = read_doc(base)
    for variant, reading in (("noise", doc["primary"]), ("zero", doc["sensitivity_zero"])):
        sets = doc["variants"][variant]["floor_sets"]
        both = sets["both"]["differences"]["cmp2_twin-cmp2_real"]
        alone = sets[other]["differences"]["cmp2_twin-cmp2_real"]
        assert M.verdict(both) == "not shown" and M.verdict(alone) != "not shown"
        assert reading["floor_set"] == "both" and reading["verdict"] == "not shown"
        assert reading["ci95"] == both["ci95"] and reading["difference"] == both["value"]
        assert alone.get("ci95") != both["ci95"]
    assert "cmp2_twin - cmp2_real: not shown" in out


# ------------------------------------------------------------------------------------------------ VLM missing
def test_vlm_missing_is_not_run(tmp_path, capsys):
    base = make_tree(tmp_path, vlm=False)
    rc, _, err = run(base, capsys)
    assert rc == 0, err
    doc = read_doc(base)
    for v in VARIANTS:
        for block in (doc["variants"][v], doc["variants"][v]["restricted"]):
            both = block["floor_sets"]["both"]
            for m in VLMS:
                assert both["models"][m]["status"] == "not run"
            assert both["differences"]["cmp1_vlm3b_gercekci-cmp1_vlm3b_base"]["status"] == "not run"
            assert both["differences"]["cmp1_vlm3b_gercekci-vlm_qwen25vl7b"]["status"] == "not run"
            assert both["differences"]["cmp1_kat1mixed-cmp1_gercekci"]["status"] == "evaluated"
        assert doc["variants"][v]["floor_sets"]["both"]["differences"]["cmp2_twin-cmp2_real"]["status"] == "evaluated"
    assert doc["hash_lists"]["cmp_vlm_preds.sha256"] == "missing"
    assert "not run" in outputs(base)[1].read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ shared draws
def test_runs_are_evaluated_together(tmp_path, capsys, monkeypatch):
    base = make_tree(tmp_path)
    calls = []
    real = S.evaluate

    def spy(crops, labels, runs, floors, b, seed, known_ids=None):
        calls.append((tuple(floors), set(runs), b, seed))
        return real(crops, labels, runs, floors, b, seed, known_ids=known_ids)

    monkeypatch.setattr(S, "evaluate", spy)
    assert run(base, capsys)[0] == 0
    assert len(calls) == 12                               # 2 variants x 3 floor sets x (all runs, restricted runs)
    full = {(m, s) for m in ("plain", "appearance", "clutter") for s in (0, 1, 2)}
    full |= {(m, 0) for m in ("vlm_qwen25vl7b", "constant_concrete", *NEW_Q)}
    restricted = {(m, s) for m in ("plain", "appearance", "clutter") for s in (0, 1, 2)}
    restricted |= {(m, 0) for m in ("vlm_qwen25vl7b", *PART1, *VLMS)}
    assert sum(runs == full for _, runs, _, _ in calls) == 6
    assert sum(runs == restricted for _, runs, _, _ in calls) == 6
    assert all((b, seed) == (400, 0) for _, _, b, seed in calls)
    # so every difference is paired over the same column draws: it equals one joint score.evaluate's difference
    labels = {(f, c): lab for f in S.FLOORS for c, lab in SITE.labels[f].items()}
    runs = {("cmp2_twin", 0): planted("noise", NEW_Q["cmp2_twin"], ("new", "cmp2_twin", "noise")),
            ("cmp2_real", 0): planted("noise", NEW_Q["cmp2_real"], ("new", "cmp2_real", "noise"))}
    ev = real(SITE.crops["noise"], labels, runs, ["Kat_1", "Kat_2"], 400, 0)
    want = S.percentile_interval(S._snap(ev.draws[("cmp2_twin", 0)] - ev.draws[("cmp2_real", 0)]))
    doc = read_doc(base)
    assert doc["variants"]["noise"]["floor_sets"]["both"]["differences"]["cmp2_twin-cmp2_real"]["ci95"] == want


# ------------------------------------------------------------------------------------------------ refusals
@pytest.mark.parametrize("rel", [f"{W}/preds_cmp/noise/cmp2_twin_seed0.csv",
                                 f"{W}/preds_cmp/zero/cmp1_gercekci_seed0.csv",
                                 f"{W}/preds_cmp_restricted/noise/cmp1_kat1mixed_seed0.csv",
                                 f"{W}/preds_cmp/noise/cmp1_vlm3b_base_seed0.csv",
                                 f"{W}/preds/noise/clutter_seed1.csv",
                                 f"{W}/preds_restricted/zero/plain_seed2.csv"])
def test_refuses_a_hash_mismatch(tmp_path, capsys, rel):
    base = make_tree(tmp_path)
    path = base / rel
    path.write_bytes(path.read_bytes() + b"\n")           # another byte, still parseable
    assert_refused(base, capsys, "differs")


def test_refuses_a_missing_registered_file_or_list(tmp_path, capsys):
    base = make_tree(tmp_path)
    (base / W / "preds_cmp" / "zero" / "cmp2_mixed_seed0.csv").unlink()
    assert_refused(base, capsys, "cmp2_mixed")
    base2 = make_tree(tmp_path / "b")
    (base2 / W / "freeze" / "cmp_part2_preds.sha256").unlink()
    assert_refused(base2, capsys, "cmp_part2_preds.sha256")
    base3 = make_tree(tmp_path / "c")
    lst = base3 / W / "freeze" / "cmp_part1_preds.sha256"
    lst.write_text("".join(ln for ln in lst.read_text().splitlines(keepends=True)
                           if "preds_cmp/noise/cmp1_gercekci" not in ln))
    assert_refused(base3, capsys, "cmp1_gercekci")


def drop_lines(path: Path, word: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    keep = [ln for ln in lines if word not in ln]
    path.write_text("".join(keep), encoding="utf-8", newline="")
    return len(lines) - len(keep)


@pytest.mark.parametrize("word", ["preds_cmp_restricted/", "preds_cmp_restricted/zero/cmp1_kat1mixed"])
def test_refuses_part1_without_its_restricted_decision(tmp_path, capsys, word):
    base = make_tree(tmp_path)                            # D121 (f): the Part 1 heads also get the restricted decision
    assert drop_lines(base / W / "freeze" / "cmp_part1_preds.sha256", word) >= 1
    assert_refused(base, capsys, "preds_cmp_restricted")


def test_refuses_a_vlm_list_that_gives_no_run(tmp_path, capsys):
    base = make_tree(tmp_path)                            # the list exists, but none of its lines is recognised
    lst = base / W / "freeze" / "cmp_vlm_preds.sha256"
    lst.write_text(lst.read_text(encoding="utf-8").replace(" *work/", " *./work/"), encoding="utf-8", newline="")
    assert_refused(base, capsys, "cmp_vlm_preds.sha256")


def test_warns_about_a_vlm_model_listed_in_one_table_only(tmp_path, capsys):
    base = make_tree(tmp_path)                            # cmp_vlm freezes the files that exist: partial is allowed
    assert drop_lines(base / W / "freeze" / "cmp_vlm_preds.sha256", "preds_cmp_restricted/noise/cmp1_vlm3b_base") == 1
    rc, out, err = run(base, capsys)
    assert rc == 0, err
    doc = read_doc(base)
    r = doc["variants"]["noise"]["restricted"]["floor_sets"]["both"]["models"]
    assert r["cmp1_vlm3b_base"]["status"] == "not run" and r["cmp1_vlm3b_gercekci"]["status"] == "evaluated"
    hits = [w for w in doc["warnings"] if "cmp1_vlm3b_base" in w and "restricted" in w and "noise" in w]
    assert len(hits) == 1 and len(doc["warnings"]) == 1
    assert "warnings: 1" in out and "Warnings: 1" in outputs(base)[1].read_text(encoding="utf-8")


def test_warns_about_a_list_line_it_does_not_recognise(tmp_path, capsys):
    base = make_tree(tmp_path)
    odd = f"{W}/preds_cmp/noise/cmp1_gercekci_seed0.csv.bak"
    lst = base / W / "freeze" / "cmp_part1_preds.sha256"   # the file does not exist: it must never be opened
    lst.write_text(lst.read_text(encoding="utf-8") + f"{'0' * 64} *{odd}\n", encoding="utf-8", newline="")
    rc, out, err = run(base, capsys)
    assert rc == 0, err
    doc = read_doc(base)
    assert len(doc["warnings"]) == 1 and odd in doc["warnings"][0] and "cmp_part1_preds.sha256" in doc["warnings"][0]
    assert "warnings: 1" in out
    assert not any(e["path"] == odd for e in doc["inputs"])


def test_refuses_missing_labels(tmp_path, capsys):
    base = make_tree(tmp_path)
    (base / W / "labels" / "user_kat12" / "user_labels_pass1.json").unlink()
    assert_refused(base, capsys, "user_labels_pass1.json")


def test_refuses_labels_that_are_not_the_users(tmp_path, capsys):
    base = make_tree(tmp_path)
    path = base / W / "labels" / "user_kat12" / "user_labels_pass1.json"
    doc = json.loads(path.read_text())
    path.write_text(json.dumps({**doc, "labeler": "agent", "development_only": True}))
    assert_refused(base, capsys, "user")


@pytest.mark.parametrize("name", ["cmp_round1.json", "cmp_round1.md"])
def test_refuses_an_existing_output(tmp_path, capsys, name):
    base = make_tree(tmp_path)
    old = base / W / "scores" / name
    old.parent.mkdir(parents=True)
    old.write_bytes(b"earlier result\n")
    rc, _, err = run(base, capsys)
    assert rc == 1 and "never overwritten" in err
    assert old.read_bytes() == b"earlier result\n"
    assert sorted(p.name for p in old.parent.iterdir()) == [name]


def test_second_run_does_not_overwrite(tmp_path, capsys):
    base = make_tree(tmp_path)
    assert run(base, capsys)[0] == 0
    before = [p.read_bytes() for p in outputs(base)]
    rc, _, err = run(base, capsys)
    assert rc == 1 and "never overwritten" in err
    assert [p.read_bytes() for p in outputs(base)] == before


def test_refuses_a_scorer_that_is_not_the_frozen_one(tmp_path, capsys):
    base = make_tree(tmp_path)
    put(base, f"{W}/freeze/step1_code.sha256", f"# synthetic\n{'0' * 64} *scripts/cmp728/score.py\n".encode())
    assert_refused(base, capsys, "frozen")
    assert M.FROZEN_SCORER_SHA256 == sha(HERE / "score.py")
