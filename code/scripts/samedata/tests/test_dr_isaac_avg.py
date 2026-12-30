"""Tests of dr_isaac_avg.py (addendum C change 5, amendment 2: weight averages of one run's checkpoints as an attempt).

Tiny MaskedMultiInputPolicy models on the spaces of dr_env.NavEnv (no storey, never stepped) stand for checkpoints. The
validation runs of dr_isaac_tune.validate_attempt use a fake split and either a fake evaluator or the real one on
hand-built planar storeys, so no storey-draw is loaded or flown. One test reads two real checkpoints of attempt a1_ft4m
(and its import.json and config.json) and only predicts on random observations with their average. Everything is
written under tmp_path; both LOG.md writers are replaced in every test.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_env as E  # noqa: E402
import dr_isaac_avg as A  # noqa: E402
import dr_isaac_train as D  # noqa: E402
import dr_isaac_tune as TU  # noqa: E402
import dr_nets as N  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402

OBS = "e2e_mask_long"
STEPS = (100, 200, 300)
VAL = [(f"v{i:02d}", 3) for i in range(TU.FULL_VAL_N)]
FAKE_SPLIT = {"test": [], "val": VAL, "train": [("ta", 3)], "sha16": {"test": "t0", "val": "v0", "train": "x0"}}
A1 = os.path.join(TU.TUNING_OUT, TU.A1_ID)


# ------------------------------------------------------------------------------------------------ helpers
@pytest.fixture(autouse=True)
def log_lines(monkeypatch, tmp_path):
    """dr_isaac_tune's LOG.md writer replaced by a recorder and paths.log_line by a refusal; two torch threads."""
    import paths
    lines = []

    def refuse(_text):
        raise AssertionError("a test reached the real LOG.md writer")
    monkeypatch.setattr(paths, "log_line", refuse)
    monkeypatch.setattr(TU, "_log_line", lines.append)
    monkeypatch.setattr(TU, "_below_normal", lambda: None)
    doc = tmp_path / "change5.md"
    doc.write_bytes(b"# protocol\n")
    monkeypatch.setattr(D, "PROTOCOL_DOC", str(doc))
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield lines
    torch.set_num_threads(before)


def _model(seed, steps=0, net=(8,), policy=N.MaskedMultiInputPolicy, **ppo):
    """A tiny PPO model with one Adam step behind it (its optimizer state is not empty)."""
    from stable_baselines3 import PPO
    kw = {"features_extractor_class": N.SmallMapExtractor,
          "features_extractor_kwargs": {"map_features": 8, "vec_features": 4},
          "net_arch": {"pi": list(net), "vf": list(net)}}
    m = PPO(policy, E.NavEnv(storey=None, **P.E2E_ENV[OBS]), seed=seed, device="cpu", policy_kwargs=kw, n_steps=8,
            batch_size=8, **ppo)
    for p in m.policy.parameters():
        p.grad = torch.ones_like(p)
    m.policy.optimizer.step()
    m.num_timesteps = steps
    return m


def _save(folder, seeds=(0, 1, 2), steps=STEPS, **kw):
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for seed, s in zip(seeds, steps, strict=True):
        path = folder / f"ckpt_{s}_steps.zip"
        _model(seed, s, **kw).save(str(path))
        out.append(str(path))
    return out


def _observations(space, n=16, seed=0):
    """n random observations; each has blocked headings and at least one free one."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        vec = rng.uniform(-1.0, 1.0, space["vec"].shape).astype(np.float32)
        flags = rng.random(E.N_HEADINGS) < 0.5
        flags[rng.integers(E.N_HEADINGS)] = True
        vec[N.MASK_LO:N.MASK_HI] = flags
        out.append({"map": rng.integers(0, 256, space["map"].shape).astype(np.uint8), "vec": vec})
    return out


def _actions(model, seed=0):
    return [int(model.predict(o, deterministic=True)[0]) for o in _observations(model.observation_space, seed=seed)]


def _source(root, steps=STEPS, name="src", **extra):
    """A finished attempt <root>/<name> with tiny checkpoints, in run_attempt's file form."""
    paths = _save(root / name / "checkpoints", steps=steps)
    models = [{"name": f"ckpt_{s}", "path": TU._posix(p), "sha16": T.sha16(p), "steps": s}
              for s, p in zip(steps, paths, strict=True)]
    cfg = {"format": TU.CONFIG_FORMAT, "id": name, "base_arm": "e2e_isaac_ft", "init": None, "init_name": None,
           "total_steps": 300, "seed": 7, "obs": OBS, "notes": "source notes"}
    (root / name / "config.json").write_bytes(T.json_bytes(cfg))
    doc = {"format": TU.TRAIN_FORMAT, "attempt": name, "steps": 300, "wall_s": 123.0, "split_sha16": {"val": "v0"},
           "models": models}
    doc.update(extra)
    (root / name / "train.json").write_bytes(T.json_bytes(doc))
    return models


def _fake_split(monkeypatch):
    monkeypatch.setattr(D, "split", lambda *a, **k: FAKE_SPLIT)
    monkeypatch.setattr(D, "held_out", lambda: ())


def _weights(path):
    return D._load_model(str(path)).policy.state_dict()


# ------------------------------------------------------------------------------------------------ averaging
def test_average_is_the_elementwise_mean_carried_by_the_last_source(tmp_path):
    paths = _save(tmp_path / "ck", steps=(300, 100, 200))
    _model(9, 250, gamma=0.5, learning_rate=0.007).save(str(tmp_path / "last.zip"))
    paths.append(str(tmp_path / "last.zip"))
    before = [T.sha16(p) for p in paths]
    out = A.average_zips(paths, str(tmp_path / "avg.zip"))
    assert out == {"dst": TU._posix(tmp_path / "avg.zip"), "sha16": T.sha16(str(tmp_path / "avg.zip")),
                   "sources": [{"path": TU._posix(p), "sha16": h, "steps": s}
                               for p, h, s in zip(paths, before, (300, 100, 200, 250), strict=True)]}
    src, got = [_weights(p) for p in paths], _weights(out["dst"])
    assert set(got) == set(src[0])
    for k, v in got.items():
        want = np.mean([s[k].numpy().astype(np.float64) for s in src], axis=0)
        assert v.dtype == src[0][k].dtype and np.array_equal(v.numpy(), want.astype(np.float32)), k
        assert v.ndim < 2 or not torch.equal(v, src[-1][k]), k
    m = D._load_model(out["dst"])
    assert (m.num_timesteps, m.gamma, m.learning_rate) == (250, 0.5, 0.007)
    assert isinstance(m.policy, N.MaskedMultiInputPolicy)
    assert [T.sha16(p) for p in paths] == before
    with pytest.raises(FileExistsError):
        A.average_zips(paths, str(tmp_path / "avg.zip"))


def test_optimizer_state_is_reset_and_its_settings_are_kept(tmp_path):
    from stable_baselines3.common.save_util import load_from_zip_file
    paths = _save(tmp_path / "ck")
    out = A.average_zips(paths, str(tmp_path / "avg.zip"))
    old = load_from_zip_file(paths[-1], device="cpu")[1]["policy.optimizer"]
    new = load_from_zip_file(out["dst"], device="cpu")[1]["policy.optimizer"]
    assert old["state"] and new["state"] == {} and new["param_groups"] == old["param_groups"]


def test_average_of_identical_models_predicts_the_same_actions(tmp_path):
    for i in range(3):
        _model(4, 10 * i).save(str(tmp_path / f"m{i}.zip"))
    out = A.average_zips([str(tmp_path / f"m{i}.zip") for i in range(3)], str(tmp_path / "avg.zip"))
    one, avg = D._load_model(str(tmp_path / "m0.zip")), D._load_model(out["dst"])
    a, b = one.policy.state_dict(), avg.policy.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    acts = _actions(one)
    assert acts == _actions(avg) == _actions(avg) and len(set(acts)) > 1
    for o, act in zip(_observations(avg.observation_space), acts, strict=True):
        assert o["vec"][N.MASK_LO + act] == 1.0             # the mask of the policy survives the averaging


def test_sources_that_do_not_match_are_refused_before_anything_is_written(tmp_path):
    from stable_baselines3.common.policies import MultiInputActorCriticPolicy
    ok = _save(tmp_path / "ck")[0]
    others = {"wide": (_model(1, net=(9,)), "has shape"), "deep": (_model(1, net=(8, 8)), "other keys"),
              "plain": (_model(1, policy=MultiInputActorCriticPolicy), "other policy_class")}
    from stable_baselines3 import PPO
    env = E.NavEnv(storey=None, **P.E2E_ENV["e2e_mask_ms"])
    kw = dict(_model(1).policy_kwargs)
    others["spaces"] = (PPO(N.MaskedMultiInputPolicy, env, device="cpu", policy_kwargs=kw, n_steps=8, batch_size=8),
                        "other observation_space")
    for name, (model, words) in others.items():
        model.save(str(tmp_path / f"{name}.zip"))
        with pytest.raises(ValueError, match=words):
            A.average_zips([ok, str(tmp_path / f"{name}.zip")], str(tmp_path / "avg.zip"))
    with pytest.raises(ValueError, match="at least 2"):
        A.average_zips([ok], str(tmp_path / "avg.zip"))
    bad = _model(2)
    with torch.no_grad():
        bad.policy.action_net.bias[0] = float("nan")
    bad.save(str(tmp_path / "nan.zip"))
    with pytest.raises(ValueError, match="action_net.bias is not finite"):
        A.average_zips([ok, str(tmp_path / "nan.zip")], str(tmp_path / "avg.zip"))
    assert not (tmp_path / "avg.zip").exists()


def test_tensors_of_another_type_must_be_identical():
    def rec(count, dtype=torch.float32):
        return {"data": {}, "policy": {"w": torch.zeros(2, dtype=dtype), "n": torch.tensor([count])}}
    assert A._mismatches(rec(1), rec(1)) == []
    assert "n is not floating" in A._mismatches(rec(1), rec(2))[0]
    assert "w has dtype torch.float64" in A._mismatches(rec(1), rec(1, torch.float64))[0]


# ------------------------------------------------------------------------------------------------ attempt
def test_make_attempt_is_validated_by_the_harness_unchanged(monkeypatch, tmp_path, log_lines):
    _fake_split(monkeypatch)
    root = tmp_path / "tuning"
    listed = _source(root)
    groups = {"avg_100_300": ["ckpt_300", "ckpt_100", "ckpt_200"], "avg_100_200": ["ckpt_100", "ckpt_200"]}
    doc = A.make_attempt("avg1", "src", groups, root=str(root))
    d = root / "avg1"
    assert sorted(os.listdir(d)) == ["config.json", "import.json", "models"]
    assert doc == TU._read_json(str(d / "import.json")) == TU._attempt_doc("avg1", str(root))
    assert doc["format"] == TU.IMPORT_FORMAT and doc["kind"] == "weight average of src" and doc["wall_s"] == 0.0
    assert [(m["name"], m["steps"]) for m in doc["models"]] == [("avg_100_300", 300), ("avg_100_200", 200)]
    assert all(set(m) == {"name", "path", "sha16", "steps"} and T.sha16(m["path"]) == m["sha16"]
               for m in doc["models"])
    assert doc["averages"]["avg_100_300"] == {"sources": listed, "carrier": "ckpt_300"}      # in step order
    assert doc["averages"]["avg_100_200"] == {"sources": listed[:2], "carrier": "ckpt_200"}
    assert doc["source_attempt"]["sha16"] == T.sha16(str(root / "src" / "train.json"))
    assert doc["source_attempt"]["wall_s"] == 123.0 and doc["partial"] is False
    assert doc["code_sha16"] == dict(TU.code_hashes(), **{"dr_isaac_avg.py": T.sha16(A.__file__)})
    cfg = TU._read_json(str(d / "config.json"))
    assert (cfg["id"], cfg["kind"], cfg["base_arm"], cfg["obs"]) == ("avg1", doc["kind"], "e2e_isaac_ft", OBS)
    assert cfg["averages"]["avg_100_200"] == ["ckpt_100", "ckpt_200"] and "source notes" not in cfg["notes"]
    want = np.mean([_weights(m["path"])["action_net.weight"].numpy().astype(float) for m in listed[:2]], axis=0)
    assert np.array_equal(_weights(doc["models"][1]["path"])["action_net.weight"].numpy(), want.astype(np.float32))
    assert len(log_lines) == 1 and "dr_isaac_avg make avg1: weight average of src" in log_lines[0]
    assert all(b"\r" not in (d / n).read_bytes() for n in ("config.json", "import.json"))

    seen = []

    def fake_jobs(jobs, workers, progress):
        for path, args, (i, draw, st) in jobs:
            model = D._load_model(path) if i == 0 else None
            if model is not None:
                seen.append((os.path.basename(path), args[2], _actions(model)))
            row = dict.fromkeys(T.ROW_KEYS, 0)
            row.update(policy=args[0], seed=0, level=args[4], columns_reachable=10, success=True, seconds=1.0,
                       columns_viewed=9 if path.endswith("avg_100_200.zip") else 8, refused_sensor_mismatch=0,
                       key=f"{draw}_s{st}")
            yield row
    monkeypatch.setattr(TU, "_run_jobs", fake_jobs)
    res = TU.validate_attempt("avg1", workers=2, root=str(root), progress=False)
    assert [s[:2] for s in seen] == [("avg_100_300.zip", True), ("avg_100_300.zip", False),
                                     ("avg_100_200.zip", True), ("avg_100_200.zip", False)]
    assert res["reached"] is True and res["first_reaching"]["model"] == "avg_100_200" and res["partial"] is False
    rec = TU.read_record(str(root))
    assert [(r["attempt"], r["model"], r["steps"], r["full"], r["reached"], r["train_wall_s"]) for r in rec] == [
        ("avg1", "avg_100_300", 300, True, False, 0.0), ("avg1", "avg_100_200", 200, True, True, 0.0)]
    assert all(r["imported"] is True and r["partial"] is False and r["base_arm"] == "e2e_isaac_ft" for r in rec)
    assert "| avg1 | avg_100_200 | 200 | 0.900 |" in (root / "record.md").read_bytes().decode("utf-8")
    assert len(log_lines) == 2 and not (root / "src" / "val").exists()


def test_the_real_evaluator_flies_the_averaged_zip(monkeypatch, tmp_path):
    _fake_split(monkeypatch)
    rect = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
            for x0, y0, x1, y1 in ((0, 0, 12, 8), (4.75, 3.75, 5.25, 4.25), (6.5, 0.0, 6.75, 2.5))]
    st = W.Storey(outline=rect[0], columns=[rect[1]], column_ids=["H00"], obstacles=[rect[2]],
                  start=np.array([1.0, 1.0]), level="hand", seed=-1)
    monkeypatch.setattr(D, "cached_train_storey", lambda draw, storey: TU.PlanarRecord.of(st))
    root = tmp_path / "smoke"
    _source(root)
    A.make_attempt("avg1", "src", {"avg": ["ckpt_100", "ckpt_300"]}, root=str(root))
    res = TU.validate_attempt("avg1", workers=1, root=str(root), limit=1, budget=15, progress=False)
    assert res["n_val"] == 1 and res["reached"] is False and [r["model"] for r in res["rows"]] == ["avg"]
    for mode in ("det", "samp"):
        doc = TU._read_json(str(root / "avg1" / "val" / f"avg_{mode}_first1.json"))
        assert len(doc["rows"]) == 1 and doc["rows"][0]["steps"] > 0 and doc["model"]["steps"] == 300


def test_the_averaged_zip_loads_in_a_process_without_this_module(tmp_path):
    paths = _save(tmp_path / "ck", steps=(1, 2, 3), learning_rate=TU.lr_function(
        {"kind": "linear", "start": 1e-3, "end": 1e-4, "from_step": 0, "to_step": 10}, 10))
    out = A.average_zips(paths, str(tmp_path / "avg.zip"))
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import dr_isaac_train as D; m = D._load_model(sys.argv[2]); "
            "o = {k: s.sample() * 0 for k, s in m.observation_space.items()}; "
            "a = m.predict(o, deterministic=True)[0]; print(int(a), m.num_timesteps, 'dr_isaac_avg' in sys.modules)")
    r = subprocess.run([sys.executable, "-B", "-c", code, A.HERE, out["dst"]], capture_output=True, text=True,
                       cwd=str(tmp_path), env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", KMP_DUPLICATE_LIB_OK="TRUE",
                                                   OMP_NUM_THREADS="1"), timeout=240)
    m = D._load_model(out["dst"])
    want = int(m.predict({k: s.sample() * 0 for k, s in m.observation_space.items()}, deterministic=True)[0])
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [str(want), "3", "False"]


def test_make_attempt_refuses_before_anything_is_written(monkeypatch, tmp_path, log_lines):
    root = tmp_path / "tuning"
    listed = _source(root)
    two = {"avg": ["ckpt_100", "ckpt_200"]}
    cases = [
        ({"avg": ["ckpt_100", "ckpt_900"]}, "has no model ckpt_900"), ({"avg": ["ckpt_100"]}, "at least 2"),
        ({"avg": []}, "at least 2"), ({"avg": ["ckpt_100", "ckpt_100"]}, "named twice"), ({}, "non-empty"),
        ([["ckpt_100", "ckpt_200"]], "non-empty"), ({"a/b": two["avg"]}, "must be plain"),
        ({"ckpt_300": two["avg"]}, "is a model name of src"), ({"avg": "ckpt_100"}, "must be a list"),
        ({"avg": two["avg"], "AVG": two["avg"]}, "must differ")]
    for groups, words in cases:
        with pytest.raises(ValueError, match=words):
            A.make_attempt("avg1", "src", groups, root=str(root))
    for bad_id in ("a b", "x" * 25, "", None):
        with pytest.raises(ValueError, match="id must be"):
            A.make_attempt(bad_id, "src", two, root=str(root))
    with pytest.raises(FileExistsError, match="never reused"):
        A.make_attempt("src", "src", two, root=str(root))
    with pytest.raises(FileNotFoundError, match="has not finished"):
        A.make_attempt("avg1", "nothing", two, root=str(root))
    # a failed attempt with checkpoints, an interrupted import and an attempt of averages
    failed = root / "failed1"
    failed.mkdir()
    (failed / "failed.json").write_bytes(T.json_bytes({"format": TU.FAILED_FORMAT, "checkpoints": listed}))
    _source(root, name="part1", partial=True)
    _source(root, name="mean1", kind="weight average of src")
    for source, words in (("failed1", "failed or was interrupted"), ("part1", "failed or was interrupted"),
                          ("mean1", "is itself a weight average of src")):
        with pytest.raises(ValueError, match=words):
            A.make_attempt("avg1", source, two, root=str(root))
    # source files that are not the listed ones: other bytes, another step count, a missing file
    _source(root, name="moved")
    doc = TU._read_json(str(root / "moved" / "train.json"))
    for key, value, exc, words in (("sha16", "0" * 16, ValueError, "changed since"),
                                   ("steps", 150, ValueError, "changed since"),
                                   ("path", str(tmp_path / "gone.zip"), FileNotFoundError, "gone.zip")):
        rows = [dict(m) for m in doc["models"]]
        rows[0][key] = value
        (root / "moved" / "train.json").write_bytes(T.json_bytes(dict(doc, models=rows)))
        with pytest.raises(exc, match=words):
            A.make_attempt("avg1", "moved", two, root=str(root))
    monkeypatch.setattr(D, "PROTOCOL_DOC", str(tmp_path / "none.md"))
    with pytest.raises(FileNotFoundError, match="pre-registration"):
        A.make_attempt("avg1", "src", two, root=str(root))
    assert not (root / "avg1").exists() and log_lines == []


# ------------------------------------------------------------------------------------------------ CLI
def test_cli_takes_json_text_or_a_json_file_and_reports_refusals(tmp_path, capsys):
    root = tmp_path / "tuning"
    _source(root)
    groups = {"avg_all": ["ckpt_100", "ckpt_200", "ckpt_300"]}
    A.main(["make", "--id", "g1", "--source", "src", "--groups", json.dumps(groups), "--root", str(root)])
    assert "g1 avg_all: ckpt_100, ckpt_200, ckpt_300 (300 steps" in capsys.readouterr().out
    (tmp_path / "groups.json").write_bytes(json.dumps(groups).encode())
    A.main(["make", "--id", "g2", "--source", "src", "--groups", str(tmp_path / "groups.json"), "--root", str(root)])
    a, b = (_weights(root / g / "models" / "avg_all.zip") for g in ("g1", "g2"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    for args, words in ((["--id", "g1", "--groups", json.dumps(groups)], "never reused"),
                        (["--id", "g3", "--groups", "{avg_all:[ckpt_100]}"], "neither a file nor JSON"),
                        (["--id", "g3", "--groups", '{"a": ["ckpt_100"]}'], "at least 2")):
        with pytest.raises(SystemExit, match=words):
            A.main(["make", "--source", "src", "--root", str(root)] + args)
    assert not (root / "g3").exists()


# ------------------------------------------------------------------------------------------------ real checkpoints
@pytest.mark.skipif(not os.path.isfile(os.path.join(A1, "import.json")), reason="attempt a1_ft4m is not on this disk")
def test_two_real_checkpoints_of_attempt_1_average_into_an_attempt(tmp_path):
    """Read-only on the real files: a1_ft4m's import.json (absolute model paths) and config.json are copied to tmp."""
    root = tmp_path / "tuning"
    (root / TU.A1_ID).mkdir(parents=True)
    for n in ("import.json", "config.json"):
        with open(os.path.join(A1, n), "rb") as fh:
            (root / TU.A1_ID / n).write_bytes(fh.read())
    names = ["ckpt_3500000", "ckpt_4000000"]
    doc = A.make_attempt("a1two", TU.A1_ID, {"avg_3500000_4000000": names}, root=str(root))
    m, = doc["models"]
    assert m["steps"] == 4_000_000 and doc["averages"][m["name"]]["carrier"] == "ckpt_4000000"
    listed = {r["name"]: r for r in TU.attempt_models(TU.A1_ID, str(root))}
    src, got = [_weights(listed[n]["path"]) for n in names], _weights(m["path"])
    assert sum(v.numel() for v in got.values()) > 700_000
    for k, v in got.items():
        want = (src[0][k].double() + src[1][k].double()) / 2
        assert torch.equal(v, want.to(v.dtype)), k
    assert all(T.sha16(listed[n]["path"]) == listed[n]["sha16"] for n in names)
    model = D._load_model(m["path"])
    acts = _actions(model)
    assert acts == _actions(model) and len(set(acts)) > 1
    for o, act in zip(_observations(model.observation_space), acts, strict=True):
        assert o["vec"][N.MASK_LO + act] == 1.0
