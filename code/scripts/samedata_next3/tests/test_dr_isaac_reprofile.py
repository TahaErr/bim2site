"""Tests of dr_isaac_reprofile.py (strategy 5: the saved models of an attempt flown with another observation profile, as
an evaluation-only attempt; .superpowers/sdd/2026-12-21-drone-isaac-train/s5/BUILD.md).

Tiny MaskedMultiInputPolicy models on the spaces of dr_env.NavEnv stand for checkpoints. The validation runs of
dr_isaac_tune.validate_attempt use a fake split and either a fake evaluator or the real one on a hand-built planar
storey, so no storey-draw is loaded or flown. One test reads the files of attempt a3_mem (config.json, train.json and
three checkpoints) and copies them into tmp_path. Everything is written under tmp_path: the tuning root is a
temporary folder in every test, and dr_isaac_tune.TUNING_OUT points into tmp_path as well. Both LOG.md writers are
replaced.
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_env as E  # noqa: E402
import dr_isaac_reprofile as R  # noqa: E402
import dr_isaac_train as D  # noqa: E402
import dr_isaac_tune as TU  # noqa: E402
import dr_nets as N  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402

NR, MEM, LONG = "e2e_mask_mem_nr", "e2e_mask_mem", "e2e_mask_long"
NAMES = ["ckpt_2000000", "ckpt_4000000", "final"]
VAL = [(f"v{i:02d}", 3) for i in range(TU.FULL_VAL_N)]
FAKE_SPLIT = {"test": [], "val": VAL, "train": [("ta", 3)], "sha16": {"test": "t0", "val": "v0", "train": "x0"}}
REAL = os.path.join(D.OUT, "tuning", "a3_mem")
TINY = {"features_extractor_class": N.SmallMapExtractor,
        "features_extractor_kwargs": {"map_features": 8, "vec_features": 4}, "net_arch": {"pi": [8], "vf": [8]}}


@pytest.fixture(autouse=True)
def log_lines(monkeypatch, tmp_path):
    """dr_isaac_tune's LOG.md writer replaced by a recorder (conftest.py makes paths.log_line refuse), a temporary
    pre-registration and a temporary default tuning root."""
    lines = []
    monkeypatch.setattr(TU, "_log_line", lines.append)
    monkeypatch.setattr(TU, "_below_normal", lambda: None)
    monkeypatch.setattr(TU, "TUNING_OUT", str(tmp_path / "default_root"))
    doc = tmp_path / "change5.md"
    doc.write_bytes(b"# protocol\n")
    monkeypatch.setattr(D, "PROTOCOL_DOC", str(doc))
    return lines


def _model(obs, seed=0, steps=0):
    from stable_baselines3 import PPO
    m = PPO(N.MaskedMultiInputPolicy, E.NavEnv(storey=None, **P.E2E_ENV[obs]), seed=seed, device="cpu",
            policy_kwargs=TINY, n_steps=8, batch_size=8)
    m.num_timesteps = steps
    return m


def _source(root, name="a3", obs=MEM, doc_name="train.json", **extra):
    """A finished attempt <root>/<name> in run_attempt's file form: two checkpoints, final.zip, the normalised
    config.json (with a revisit term and trap-state resets) and train.json."""
    d = root / name
    (d / "checkpoints").mkdir(parents=True)
    models = []
    for i, (n, s) in enumerate(zip(NAMES, (2_000_000, 4_000_000, 4_000_016), strict=True)):
        p = d / "final.zip" if n == "final" else d / "checkpoints" / f"{n}_steps.zip"
        _model(obs, i, s).save(str(p))
        models.append({"name": n, "path": TU._posix(p), "sha16": T.sha16(str(p)), "steps": s})
    cfg = TU.validate_config({"id": name, "base_arm": "e2e_isaac_ft", "init": None, "obs": obs, "seed": 0,
                              "total_steps": 4_000_000, "env": {"revisit_penalty": -0.03, "shaping": 0.2},
                              "traps": {"share": 0.8}})
    (d / "config.json").write_bytes(T.json_bytes(cfg))
    doc = {"format": TU.TRAIN_FORMAT, "attempt": name, "steps": 4_000_016, "wall_s": 5400.0,
           "split_sha16": {"val": "v0"}, "models": models}
    doc.update(extra)
    (d / doc_name).write_bytes(T.json_bytes(doc))
    return models


def _fake_split(monkeypatch):
    monkeypatch.setattr(D, "split", lambda *a, **k: FAKE_SPLIT)
    monkeypatch.setattr(D, "held_out", lambda: ())


def _files(folder):
    return sorted(os.path.relpath(os.path.join(r, f), folder).replace("\\", "/")
                  for r, _d, fs in os.walk(folder) for f in fs)


# ------------------------------------------------------------------------------------------------ make
def test_make_copies_the_models_and_validate_flies_them_with_the_new_profile(monkeypatch, tmp_path, log_lines):
    _fake_split(monkeypatch)
    root = tmp_path / "tuning"
    listed = _source(root)
    before = _files(root / "a3")
    doc = R.make_attempt("a3nr", "a3", NAMES, NR, root=str(root))
    d = root / "a3nr"
    assert _files(d) == ["checkpoints/ckpt_2000000.zip", "checkpoints/ckpt_4000000.zip", "checkpoints/final.zip",
                         "config.json", "import.json"]
    assert doc == TU._read_json(str(d / "import.json")) == TU._attempt_doc("a3nr", str(root))
    assert doc["format"] == TU.IMPORT_FORMAT and doc["kind"] == "evaluation only: models of a3 flown with " + NR
    assert (doc["obs"], doc["source_obs"], doc["wall_s"], doc["steps_trained"], doc["partial"]) == (
        NR, MEM, 0.0, 0, False)
    for m, src in zip(doc["models"], listed, strict=True):
        assert set(m) == {"name", "path", "sha16", "steps"}
        assert (m["name"], m["sha16"], m["steps"]) == (src["name"], src["sha16"], src["steps"])
        assert m["path"] == TU._posix(d / "checkpoints" / f"{m['name']}.zip") and T.sha16(m["path"]) == m["sha16"]
        with open(m["path"], "rb") as a, open(src["path"], "rb") as b:
            assert a.read() == b.read()
        assert doc["copies"][m["name"]] == {"source": src["path"], "sha16": src["sha16"]}
    assert doc["source_attempt"]["sha16"] == T.sha16(str(root / "a3" / "train.json"))
    assert doc["source_attempt"]["config_sha16"] == T.sha16(str(root / "a3" / "config.json"))
    assert doc["code_sha16"] == dict(TU.code_hashes(), **{"dr_isaac_reprofile.py": T.sha16(R.__file__)})
    cfg = TU._read_json(str(d / "config.json"))
    src_cfg = TU._read_json(str(root / "a3" / "config.json"))
    assert (cfg["id"], cfg["obs"], cfg["evaluation_only"], cfg["imported"], cfg["source_attempt"]) == (
        "a3nr", NR, True, True, "a3")
    assert cfg["env"] == dict(P.E2E_ENV[NR], shaping=0.2) and cfg["env"]["no_reverse"] == 8
    assert cfg["notes"].startswith("evaluation only, no training: byte copies of ckpt_2000000, ckpt_4000000, final "
                                   "of a3")
    assert {k: v for k, v in cfg.items() if k in ("base_arm", "seed", "total_steps", "ppo", "revisit", "traps")} == {
        k: src_cfg[k] for k in ("base_arm", "seed", "total_steps", "ppo", "revisit", "traps")}
    assert len(log_lines) == 1 and log_lines[0].startswith("dr_isaac_reprofile make a3nr: evaluation only")
    assert all(b"\r" not in (d / n).read_bytes() for n in ("config.json", "import.json"))
    assert _files(root / "a3") == before and all(T.sha16(m["path"]) == m["sha16"] for m in listed)

    seen = []

    def fake_jobs(jobs, workers, progress):
        for path, args, (i, draw, st) in jobs:
            if i == 0:
                seen.append((os.path.basename(path), args[2], args[5]))
            row = dict.fromkeys(T.ROW_KEYS, 0)
            row.update(policy=args[0], seed=0, level=args[4], columns_reachable=10, success=True, seconds=1.0,
                       columns_viewed=9 if path.endswith("ckpt_4000000.zip") else 8, refused_sensor_mismatch=0,
                       key=f"{draw}_s{st}")
            yield row
    monkeypatch.setattr(TU, "_run_jobs", fake_jobs)
    res = TU.validate_attempt("a3nr", workers=2, root=str(root), progress=False)
    assert seen == [(f"{n}.zip", det, NR) for n in NAMES for det in (True, False)]
    # s5/FIX.md: without the user's ruling the rows are recorded but count neither for the stop rule nor the selection
    assert res["reached"] is False and res["first_reaching"] is None and res["partial"] is False
    assert "evaluation only, not counted without the user's ruling" in log_lines[-1]
    rec = TU.read_record(str(root))
    assert [(r["attempt"], r["model"], r["steps"], r["full"], r["train_wall_s"]) for r in rec] == [
        ("a3nr", n, s, True, 0.0) for n, s in (("ckpt_2000000", 2_000_000), ("ckpt_4000000", 4_000_000),
                                              ("final", 4_000_016))]
    assert all(r["notes"] == cfg["notes"] and r["imported"] is True for r in rec)
    assert all(r["evaluation_only"] is True and r["user_ruling"] is None and r["reached"] is False for r in rec)
    assert cfg["user_ruling"] is None and TU.select_model(rec) is None
    page = (root / "record.md").read_bytes().decode("utf-8")
    assert f"- a3nr: {cfg['notes']}." in page.splitlines()
    assert "| a3nr | ckpt_4000000 (eval only, not counted) | 4,000,000 | 0.900 |" in page
    val = TU._read_json(str(d / "val" / "final_det.json"))
    assert val["obs"] == NR and val["settings"] == P.E2E_ENV[NR] and not (root / "a3" / "val").exists()


def test_the_real_evaluator_flies_the_copies_with_the_rules(monkeypatch, tmp_path):
    _fake_split(monkeypatch)
    rect = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
            for x0, y0, x1, y1 in ((0, 0, 12, 8), (4.75, 3.75, 5.25, 4.25), (6.5, 0.0, 6.75, 2.5))]
    st = W.Storey(outline=rect[0], columns=[rect[1]], column_ids=["H00"], obstacles=[rect[2]],
                  start=np.array([1.0, 1.0]), level="hand", seed=-1)
    monkeypatch.setattr(D, "cached_train_storey", lambda draw, storey: TU.PlanarRecord.of(st))
    flags = []
    real_obs = E.NavEnv._obs

    def obs_spy(env):
        o = real_obs(env)
        flags.append((env.flag_fallback, env.no_reverse, env.ep.last_move))
        return o
    monkeypatch.setattr(E.NavEnv, "_obs", obs_spy)
    root = tmp_path / "smoke"
    _source(root)
    R.make_attempt("a3nr", "a3", ["final"], NR, root=str(root))
    res = TU.validate_attempt("a3nr", workers=1, root=str(root), limit=1, budget=15, progress=False)
    assert res["n_val"] == 1 and [r["model"] for r in res["rows"]] == ["final"]
    for mode in ("det", "samp"):
        doc = TU._read_json(str(root / "a3nr" / "val" / f"final_{mode}_first1.json"))
        assert doc["obs"] == NR and doc["settings"]["no_reverse"] == 8 and doc["rows"][0]["steps"] == 15
    assert flags and all(f[:2] == (True, 8) for f in flags) and any(f[2] is not None for f in flags)


def test_a_failed_source_gives_partial_rows_and_an_import_source_is_read_as_well(monkeypatch, tmp_path):
    root = tmp_path / "tuning"
    listed = _source(root, "f1")
    (root / "f1" / "train.json").rename(root / "f1" / "moved.json")
    (root / "f1" / "failed.json").write_bytes(T.json_bytes({"format": TU.FAILED_FORMAT, "checkpoints": listed[:2]}))
    doc = R.make_attempt("f1nr", "f1", NAMES[:2], NR, root=str(root))
    assert doc["partial"] is True and doc["source_attempt"]["document"].endswith("f1/failed.json")
    with pytest.raises(ValueError, match="has no model final"):
        R.make_attempt("f1nr2", "f1", NAMES, NR, root=str(root))
    _source(root, "i1", doc_name="import.json")
    assert R.make_attempt("i1nr", "i1", ["final"], NR, root=str(root))["models"][0]["name"] == "final"


def test_make_refuses_before_anything_is_written(monkeypatch, tmp_path, log_lines):
    root = tmp_path / "tuning"
    listed = _source(root)
    _source(root, "long1", obs=LONG)
    cases = [(("a3", ["ckpt_9"], NR), ValueError, "has no model ckpt_9"),
             (("a3", [], NR), ValueError, "non-empty"),
             (("a3", ["final", "final"], NR), ValueError, "named twice"),
             (("a3", NAMES, MEM), ValueError, "the profile a3 was trained with"),
             (("a3", NAMES, "e2e_mask_xx"), ValueError, "obs must be one of"),
             (("long1", ["final"], NR), ValueError, "unlike the obs profile e2e_mask_mem_nr"),
             (("a3", ["final"], "e2e_mask_ms"), ValueError, "unlike the obs profile e2e_mask_ms"),
             (("nothing", ["final"], NR), FileNotFoundError, "has not finished")]
    for args, exc, words in cases:
        with pytest.raises(exc, match=words):
            R.make_attempt("new1", *args, root=str(root))
    for bad_id in ("a b", "x" * 25, "", None):
        with pytest.raises(ValueError, match="id must be"):
            R.make_attempt(bad_id, "a3", NAMES, NR, root=str(root))
    with pytest.raises(FileExistsError, match="never reused"):
        R.make_attempt("long1", "a3", NAMES, NR, root=str(root))
    # a source file that is not the listed one any more: other bytes, a missing file
    doc = TU._read_json(str(root / "a3" / "train.json"))
    for key, value, exc, words in (("sha16", "0" * 16, ValueError, "changed since"),
                                   ("path", str(tmp_path / "gone.zip"), FileNotFoundError, "gone.zip")):
        rows = [dict(m) for m in doc["models"]]
        rows[1][key] = value
        (root / "a3" / "train.json").write_bytes(T.json_bytes(dict(doc, models=rows)))
        with pytest.raises(exc, match=words):
            R.make_attempt("new1", "a3", NAMES, NR, root=str(root))
    (root / "a3" / "train.json").write_bytes(T.json_bytes(doc))
    R.make_attempt("a3nr", "a3", ["final"], NR, root=str(root))
    with pytest.raises(ValueError, match="is itself an evaluation-only attempt"):
        R.make_attempt("new1", "a3nr", ["final"], LONG, root=str(root))
    monkeypatch.setattr(D, "PROTOCOL_DOC", str(tmp_path / "none.md"))
    with pytest.raises(FileNotFoundError, match="pre-registration"):
        R.make_attempt("new1", "a3", NAMES, NR, root=str(root))
    assert not (root / "new1").exists() and len(log_lines) == 1
    assert all(T.sha16(m["path"]) == m["sha16"] for m in listed)
    assert not os.path.exists(TU.TUNING_OUT)


def _nine_of_ten(jobs, workers, progress):
    for _path, args, (_i, draw, st) in jobs:
        row = dict.fromkeys(T.ROW_KEYS, 0)
        row.update(policy=args[0], seed=0, level=args[4], columns_reachable=10, success=True, seconds=1.0,
                   columns_viewed=9, refused_sensor_mismatch=0, key=f"{draw}_s{st}")
        yield row


RULING = "user, 22 Dec 2026 10:00: the models of a3 flown with e2e_mask_mem_nr count for the stop rule"


def test_the_users_ruling_given_to_make_lets_the_rows_count(monkeypatch, tmp_path, log_lines, capsys):
    """s5/FIX.md: the ruling is written into config.json before any flight, so the record rows carry it."""
    _fake_split(monkeypatch)
    root = tmp_path / "tuning"
    _source(root)
    for bad in ("  ", 5):
        with pytest.raises(ValueError, match="ruling"):
            R.make_attempt("bad1", "a3", ["final"], NR, root=str(root), ruling=bad)
    assert not (root / "bad1").exists()
    R.make_attempt("a3nr", "a3", ["final"], NR, root=str(root), ruling=RULING)
    assert TU._read_json(str(root / "a3nr" / "config.json"))["user_ruling"] == RULING
    assert RULING in log_lines[-1]
    monkeypatch.setattr(TU, "_run_jobs", _nine_of_ten)
    res = TU.validate_attempt("a3nr", workers=1, root=str(root), progress=False)
    rec = TU.read_record(str(root))
    assert res["reached"] is True and rec[0]["user_ruling"] == RULING and rec[0]["evaluation_only"] is True
    assert TU.select_model(rec)["row"]["attempt"] == "a3nr"
    R.main(["make", "--id", "c1", "--source", "a3", "--models", "final", "--obs", NR, "--root", str(root),
            "--ruling", RULING])
    assert TU._read_json(str(root / "c1" / "config.json"))["user_ruling"] == RULING
    R.main(["make", "--id", "c2", "--source", "a3", "--models", "final", "--obs", NR, "--root", str(root)])
    assert TU._read_json(str(root / "c2" / "config.json"))["user_ruling"] is None
    assert "do not count for the stop rule" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ CLI
def test_cli_takes_a_comma_list_and_reports_refusals(tmp_path, capsys):
    root = tmp_path / "tuning"
    _source(root)
    R.main(["make", "--id", "c1", "--source", "a3", "--models", "ckpt_2000000,final", "--obs", NR, "--root",
            str(root)])
    out = capsys.readouterr().out
    assert "c1 ckpt_2000000: byte copy of a3 ckpt_2000000 (2000000 steps, sha16 " in out and "c1 final:" in out
    assert [m["name"] for m in TU.attempt_models("c1", str(root))] == ["ckpt_2000000", "final"]
    for args, words in ((["--id", "c1", "--models", "final"], "never reused"),
                        (["--id", "c2", "--models", "final,nope"], "has no model nope"),
                        (["--id", "c2", "--models", " , "], "non-empty")):
        with pytest.raises(SystemExit, match=words):
            R.main(["make", "--source", "a3", "--obs", NR, "--root", str(root)] + args)
    assert not (root / "c2").exists()


# ------------------------------------------------------------------------------------------------ real checkpoints
@pytest.mark.skipif(not os.path.isfile(os.path.join(REAL, "train.json")), reason="attempt a3_mem is not on this disk")
def test_three_real_models_of_a3_mem_become_an_nr_attempt(tmp_path):
    """Read-only on the real files: a3_mem's config.json and train.json (absolute model paths) are copied to tmp."""
    root = tmp_path / "tuning"
    (root / "a3_mem").mkdir(parents=True)
    for n in ("config.json", "train.json"):
        with open(os.path.join(REAL, n), "rb") as fh:
            (root / "a3_mem" / n).write_bytes(fh.read())
    listed = {m["name"]: m for m in TU.attempt_models("a3_mem", str(root))}
    doc = R.make_attempt("a3_mem_nr", "a3_mem", NAMES, NR, root=str(root))
    assert [m["name"] for m in doc["models"]] == NAMES
    for m in doc["models"]:
        assert m["sha16"] == listed[m["name"]]["sha16"] == T.sha16(m["path"]) == T.sha16(listed[m["name"]]["path"])
    model = D._load_model(doc["models"][-1]["path"])
    env = E.NavEnv(storey=W.make_storey(2, "mid"), **P.E2E_ENV[NR])
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        a = int(model.predict(obs, deterministic=True)[0])
        assert obs["vec"][N.MASK_LO + a] == 1.0
        obs, *_ = env.step(a)
