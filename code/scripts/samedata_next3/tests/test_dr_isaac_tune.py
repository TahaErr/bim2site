"""Tests of dr_isaac_tune.py (addendum C change 5, amendment 2: adaptive tuning judged on the 24 validation
storey-draws; plan .superpowers/sdd/2026-12-21-drone-isaac-train/tuning_plan.md).

Config validation, schedules, the mixed storey source, a tiny training attempt and its validation, the refusal
attribution, the import of a protocol run, the tuning record and table, the GPU queue helper and the CLI. Round 2
(controller rulings): the protocol-budget stop rule, partial attempts (failed or interrupted) and their selection,
the cuda refusal and the queue's training environment, the revisit term, the round 2 configs and the placeholder
init (these two tests read the configs and tuning_plan_attempts.md in .superpowers/sdd). Training and
validation fly hand-built planar storeys through a fake storey loader (as test_dr_isaac_train.py does) and write only
under tmp_path; the module's LOG.md writer is replaced by a recorder, so LOG.md is never written. The only real
storey-draw data read is the split (no storey-draw is loaded, none of the 40 held-out ones in any case).
"""
import dataclasses
import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_env as E  # noqa: E402
import dr_isaac_train as D  # noqa: E402
import dr_isaac_tune as TU  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402

FAKE_SPLIT = {"test": [], "val": [("va", 3), ("vb", 4), ("vc", 5)], "train": [("ta", 3), ("tb", 4)],
              "sha16": {"test": "t0", "val": "v0", "train": "x0"}, "counts": {}, "val_n": 3, "seed": 1}
LIN = {"kind": "linear", "start": 0.02, "end": 0.0, "from_step": 100, "to_step": 300}
EXP = {"kind": "exponential", "start": 1e-3, "end": 1e-5, "from_step": 0, "to_step": 200}


# ------------------------------------------------------------------------------------------------ helpers
def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _hand_storey(seed=-1, shift=0.0):
    """Outline 12 x 8 m, two 0.5 m columns, one wall at x 6.5 to 6.75 m (not in the BIM prior); start (1, 1)."""
    cols = [_rect(4.75 + shift, 3.75, 5.25 + shift, 4.25), _rect(8.75, 5.75, 9.25, 6.25)]
    return W.Storey(outline=_rect(0, 0, 12, 8), columns=cols, column_ids=["H00", "H01"],
                    obstacles=[_rect(6.5, 0.0, 6.75, 2.5)], start=np.array([1.0, 1.0]), level="hand", seed=seed)


@dataclasses.dataclass(eq=False)
class _HandRecord(D.TrainStorey):
    """A TrainStorey whose sensor is the planar grid scan, or a blind sensor (max range on every beam)."""

    blind: bool = False

    def scan(self, xy):
        return np.full(W.N_BEAMS, W.MAX_RANGE) if self.blind else W.scan(self.true, xy)


def _fake_loader(calls, blind=False):
    def load(draw, storey):
        calls.append((draw, storey))
        st = _hand_storey(seed=int(storey), shift=1.0 if draw.endswith("b") else 0.0)
        return _HandRecord(key=f"{draw}_s{storey}", draw=draw, storey_index=int(storey), floor_top=0.0, storey=st,
                           true=W.true_grid(st), section=None, blind=blind)
    return load


class _Model:
    def __init__(self, fn):
        self.fn = fn

    def predict(self, obs, deterministic=True):
        return np.array(self.fn(obs, deterministic)), None


def _fake_data(mp, tmp_path, calls=None, blind=False):
    """Patch the split, the storey loader, the held-out list, the protocol doc and the LOG.md writer."""
    doc = tmp_path / "change5.md"
    if not doc.exists():
        doc.write_bytes(b"# protocol\n")
    lines = []
    mp.setattr(D, "split", lambda *a, **k: FAKE_SPLIT)
    mp.setattr(D, "cached_train_storey", _fake_loader([] if calls is None else calls, blind))
    mp.setattr(D, "held_out", lambda: ())
    mp.setattr(D, "PROTOCOL_DOC", str(doc))
    mp.setattr(TU, "_log_line", lines.append)
    return lines


def _cfg(**kw):
    c = {"id": "t1", "base_arm": "e2e_isaac_ft", "total_steps": 256, "seed": 0, "n_envs": 2, "checkpoint_every": 128,
         "actor_warmup": 0, "ppo": {"n_steps": 64, "batch_size": 64, "n_epochs": 1}}
    c.update(kw)
    return c


def _same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


# ------------------------------------------------------------------------------------------------ config
def test_validate_config_fills_the_base_arm_defaults():
    cfg = TU.validate_config({"id": "a2_lr", "base_arm": "e2e_isaac_ft", "total_steps": 2_000_000, "seed": 0})
    assert cfg["format"] == TU.CONFIG_FORMAT and cfg["id"] == "a2_lr" and cfg["base_arm"] == "e2e_isaac_ft"
    assert _same(cfg["init"], D.PROTOCOL["e2e_isaac_ft"]["init"]) and cfg["init_name"] == "e2e_mask_long"
    assert cfg["n_envs"] == 16 and cfg["actor_warmup"] == 100_000 and cfg["checkpoint_every"] == 500_000
    assert cfg["ppo"] == {"learning_rate": 3e-4, "n_steps": 512, "batch_size": 1024, "n_epochs": 4, "clip_range": 0.2,
                          "gamma": 0.995, "gae_lambda": 0.95, "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5}
    assert cfg["ppo_overrides"] == {} and cfg["env_overrides"] == {} and cfg["obs"] == "e2e_mask_long"
    assert cfg["env"] == P.E2E_ENV["e2e_mask_long"] and cfg["ent_schedule"] is None and cfg["lr_schedule"] is None
    assert cfg["mixture"] == {"planar_share": 0.0, "planar_levels": list(W.LEVELS),
                              "planar_level_weights": [0.2, 0.3, 0.5], "planar_seed_range": [0, 1000]}
    sc = TU.validate_config({"id": "s1", "base_arm": "e2e_isaac_scratch", "total_steps": 1_000_000, "seed": 3})
    assert sc["init"] is None and sc["init_name"] is None and sc["actor_warmup"] == 0 and sc["seed"] == 3
    none = TU.validate_config({"id": "n1", "base_arm": "e2e_isaac_ft", "total_steps": 400_000, "seed": 0,
                               "init": None})
    assert none["init"] is None and none["actor_warmup"] == 0 and none["checkpoint_every"] is None
    ms = TU.validate_config({"id": "m1", "base_arm": "e2e_isaac_ft", "total_steps": 1_000_000, "seed": 0,
                             "init": "e2e_mask_ms", "obs": "e2e_mask_ms", "actor_warmup": 0})
    assert ms["init_name"] == "e2e_mask_ms" and ms["env"]["fine_channels"] is True
    full = TU.validate_config(_cfg(total_steps=512, ent_schedule=LIN, lr_schedule=EXP,
                                   env={"refused_penalty": -0.2, "shaping": 0.05},
                                   mixture={"planar_share": 0.3, "planar_levels": ["mid", "high"],
                                            "planar_level_weights": [0.4, 0.6], "planar_seed_range": [0, 500]},
                                   notes="lower entropy"))
    assert full["ppo"]["n_steps"] == 64 and full["ppo_overrides"] == {"n_steps": 64, "batch_size": 64, "n_epochs": 1}
    assert full["env"]["refused_penalty"] == -0.2 and full["env"]["shaping"] == 0.05
    assert full["env_overrides"] == {"refused_penalty": -0.2, "shaping": 0.05} and full["notes"] == "lower entropy"
    assert full["ent_schedule"] == LIN and full["lr_schedule"] == EXP and full["mixture"]["planar_share"] == 0.3


def test_validate_config_refuses_bad_values_before_any_work(tmp_path):
    bad_zip = str(tmp_path / "missing.zip")
    cases = [
        ({"bogus": 1}, "unknown key bogus"),
        ({"id": "a b"}, "id"), ({"id": "x" * 40}, "id"), ({"base_arm": "e2e_mask_long"}, "base_arm"),
        ({"total_steps": 0}, "total_steps"), ({"total_steps": 1.5}, "total_steps"), ({"total_steps": True}, "total_"),
        ({"seed": -1}, "seed"), ({"n_envs": 0}, "n_envs"), ({"n_envs": 64}, "n_envs"),
        ({"ppo": {"lr": 1}}, "unknown key ppo.lr"), ({"ppo": {"learning_rate": -1.0}}, "ppo.learning_rate"),
        ({"ppo": {"learning_rate": 0.5}}, "ppo.learning_rate"), ({"ppo": {"gamma": 1.5}}, "ppo.gamma"),
        ({"ppo": {"n_steps": 64, "batch_size": 100}}, "batch_size"), ({"ppo": {"clip_range": 0.0}}, "clip_range"),
        ({"ppo": {"n_epochs": 0}}, "n_epochs"), ({"ppo": {"ent_coef": 0.0}, "ent_schedule": LIN}, "ent_coef"),
        ({"ppo": {"learning_rate": 1e-4}, "lr_schedule": EXP}, "learning_rate"),
        ({"ent_schedule": dict(LIN, kind="cosine")}, "ent_schedule.kind"),
        ({"ent_schedule": dict(LIN, kind="exponential", end=0.0)}, "exponential"),
        ({"ent_schedule": dict(LIN, from_step=300, to_step=100)}, "from_step"),
        ({"ent_schedule": dict(LIN, to_step=10_000)}, "to_step"),
        ({"ent_schedule": dict(LIN, extra=1)}, "unknown key ent_schedule.extra"),
        ({"ent_schedule": dict(LIN, start=2.0)}, "ent_schedule.start"),
        ({"lr_schedule": dict(EXP, start=0.5)}, "lr_schedule.start"),
        ({"env": {"stop_action": True}}, "unknown key env.stop_action"),
        ({"env": {"budget_factor": 2}}, "unknown key env.budget_factor"),
        ({"env": {"refused_penalty": 1.0}}, "env.refused_penalty"), ({"env": {"shaping_on_end": 1}}, "shaping_on_end"),
        ({"obs": "e2e_mask"}, "obs"), ({"obs": "e2e_mask_ms"}, "observation"), ({"init": bad_zip}, "init"),
        ({"init": "e2e_mask_ms"}, "observation"),
        ({"mixture": {"planar_share": 1.0}}, "planar_share"),
        ({"mixture": {"planar_share": 0.2, "planar_seed_range": [0, 1001]}}, "training seeds"),
        ({"mixture": {"planar_share": 0.2, "planar_seed_range": [1000, 1050]}}, "training seeds"),
        ({"mixture": {"planar_share": 0.2, "planar_level_weights": [0.5, 0.5]}}, "planar_level_weights"),
        ({"mixture": {"planar_share": 0.2, "planar_levels": ["huge"], "planar_level_weights": None}}, "planar_levels"),
        ({"mixture": {"planar_share": 0.2, "planar_level_weights": [0.5, 0.6, -0.1]}}, "planar_level_weights"),
        ({"mixture": {"shares": 1}}, "unknown key mixture.shares"),
        ({"actor_warmup": 10_000}, "actor_warmup"), ({"init": None, "actor_warmup": 64}, "actor_warmup"),
        ({"checkpoint_every": 129}, "checkpoint_every"), ({"checkpoint_every": 512}, "checkpoint_every"),
        ({"notes": 5}, "notes"),
    ]
    for change, word in cases:
        with pytest.raises(ValueError, match=word):
            TU.validate_config(_cfg(**change))
    with pytest.raises(ValueError, match="mapping"):
        TU.validate_config(["not", "a", "dict"])
    for key in ("id", "base_arm", "total_steps", "seed"):
        c = _cfg()
        del c[key]
        with pytest.raises(ValueError, match=f"missing key {key}"):
            TU.validate_config(c)
    with pytest.raises(ValueError) as exc:
        TU.validate_config(_cfg(seed=-1, n_envs=0))
    assert "seed" in str(exc.value) and "n_envs" in str(exc.value)


# ------------------------------------------------------------------------------------------------ schedules
def test_schedule_values_and_a_portable_learning_rate_function(tmp_path):
    assert TU.schedule_value(LIN, 0) == 0.02 and TU.schedule_value(LIN, 100) == 0.02
    assert TU.schedule_value(LIN, 200) == pytest.approx(0.01) and TU.schedule_value(LIN, 300) == 0.0
    assert TU.schedule_value(LIN, 10 ** 7) == 0.0
    assert TU.schedule_value(EXP, 100) == pytest.approx(1e-4) and TU.schedule_value(EXP, 200) == pytest.approx(1e-5)
    f = TU.lr_function(EXP, 400)
    assert f(1.0) == pytest.approx(1e-3) and f(0.75) == pytest.approx(1e-4) and f(0.0) == pytest.approx(1e-5)
    import cloudpickle
    code = "import cloudpickle, sys; f = cloudpickle.loads(sys.stdin.buffer.read()); print(repr(f(0.75)))"
    out = subprocess.run([sys.executable, "-I", "-c", code], input=cloudpickle.dumps(f), capture_output=True,
                         cwd=str(tmp_path), check=True)
    assert float(out.stdout.decode().strip()) == pytest.approx(1e-4)


def test_schedule_callback_sets_ent_coef_before_each_update():
    cfg = TU.validate_config(_cfg(total_steps=400, checkpoint_every=None, ent_schedule=LIN, lr_schedule=EXP))
    cb = TU.make_schedule_callback(cfg)
    model = types.SimpleNamespace(num_timesteps=0, ent_coef=0.5)
    cb.init_callback(model)
    cb.on_training_start({}, {})
    assert model.ent_coef == 0.02
    for t, want in ((64, 0.02), (200, 0.01), (384, 0.0)):
        model.num_timesteps = t
        cb.on_rollout_end()
        assert model.ent_coef == pytest.approx(want)
    assert [r["t"] for r in cb.trace] == [64, 200, 384]
    assert [r["ent_coef"] for r in cb.trace] == pytest.approx([0.02, 0.01, 0.0])
    assert cb.trace[1]["learning_rate"] == pytest.approx(TU.schedule_value(EXP, 200))
    plain = TU.make_schedule_callback(TU.validate_config(_cfg(checkpoint_every=None)))
    m2 = types.SimpleNamespace(num_timesteps=64, ent_coef=0.01)
    plain.init_callback(m2)
    plain.on_training_start({}, {})
    plain.on_rollout_end()
    assert m2.ent_coef == 0.01 and plain.trace == [{"t": 64, "ent_coef": 0.01, "learning_rate": 3e-4}]


# ------------------------------------------------------------------------------------------------ storey source
def test_mixed_source_draws_as_isaac_storeys_without_planar_share_and_refuses_held_out():
    keys = [("ta", 3), ("tb", 4), ("tc", 5)]
    iso = D.IsaacStoreys(keys, reuse_steps=0, loader=_fake_loader([]), held=())
    mix = TU.MixedStoreys(keys, reuse_steps=0, loader=_fake_loader([]), held=())
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    assert [iso(r1).key for _ in range(12)] == [mix(r2).key for _ in range(12)]
    with pytest.raises(ValueError, match="held out"):
        TU.MixedStoreys([("ta", 3)], loader=_fake_loader([]), held=[("ta", 3)])
    with pytest.raises(ValueError, match="training seeds"):
        TU.MixedStoreys(keys, loader=_fake_loader([]), held=(), planar_share=0.5, planar_seed_range=(990, 1001))
    with pytest.raises(ValueError, match="planar_share"):
        TU.MixedStoreys(keys, loader=_fake_loader([]), held=(), planar_share=1.0)
    calls = []
    keep = TU.MixedStoreys(keys, reuse_steps=5, loader=_fake_loader(calls), held=())
    rng = np.random.default_rng(0)
    a = keep(rng)
    keep.used = 4
    assert keep(rng) is a and len(calls) == 1
    keep.used = 5
    keep(rng)
    assert len(calls) == 2 and keep.used == 0
    p = TU.MixedStoreys(keys, reuse_steps=0, loader=_fake_loader([]), held=(), planar_share=0.99,
                        planar_levels=("low",), planar_level_weights=None, planar_seed_range=(10, 12))
    rec = p(np.random.default_rng(0))
    assert isinstance(rec, TU.PlanarRecord) and rec.storey.level == "low" and 10 <= rec.storey.seed < 12
    assert rec.key == f"planar_low_{rec.storey.seed}" and rec.true is W.true_grid(rec.storey)
    xy = np.asarray(rec.storey.start, float)
    assert np.array_equal(rec.scan(xy), W.scan(rec.true, xy))
    d = p.describe()
    assert d["class"] == "MixedStoreys" and d["planar_share"] == 0.99 and d["planar_seed_range"] == [10, 12]
    assert d["keys_sha16"] == D.list_sha16(keys)


def test_training_source_is_the_training_split():
    cfg = TU.validate_config(_cfg(mixture={"planar_share": 0.25}))
    src = TU.training_source(cfg)
    sp = D.split()
    assert src.keys == sp["train"] and D.list_sha16(src.keys) == "c1ec9e9f5a79eb7b" and len(src.keys) == 96
    assert not set(src.keys) & (set(sp["val"]) | set(sp["test"]))
    assert src.planar_share == 0.25 and src.reuse_steps == D.REUSE_STEPS and src.loader is None
    assert src.planar_level_weights == (0.2, 0.3, 0.5)


def test_planar_record_flies_like_a_plain_navenv():
    src = TU.MixedStoreys([("ta", 3)], reuse_steps=0, loader=_fake_loader([]), held=(), planar_share=0.99,
                          planar_levels=("low",), planar_level_weights=None, planar_seed_range=(3, 4))
    env = D.IsaacNavEnv(src)
    obs, info = env.reset(seed=1)
    st = env.record.storey
    assert info["key"] == env.record.key == "planar_low_3"
    plain = E.NavEnv(storey=st, **D.ENV_SETTINGS)
    obs2, _ = plain.reset(seed=1, options={"storey": st})
    assert np.array_equal(obs["map"], obs2["map"]) and np.array_equal(obs["vec"], obs2["vec"])
    for k in range(15):
        o1, r1, t1, u1, _ = env.step(k % 8)
        o2, r2, t2, u2, _ = plain.step(k % 8)
        assert np.array_equal(o1["map"], o2["map"]) and np.array_equal(o1["vec"], o2["vec"])
        assert (r1, t1, u1) == (r2, t2, u2)


# ------------------------------------------------------------------------------------------------ training
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """One tiny attempt (256 steps, 2 dummy envs, planar share 0.5, entropy schedule, refused penalty override, the
    revisit term), trained once under its own temporary patches; the patches are undone before any test runs."""
    tmp = tmp_path_factory.mktemp("tiny")
    root = tmp / "tuning"
    mp = pytest.MonkeyPatch()
    calls = []
    try:
        lines = _fake_data(mp, tmp, calls)
        cfg = _cfg(ent_schedule={"kind": "linear", "start": 0.02, "end": 0.0, "from_step": 0, "to_step": 256},
                   env={"refused_penalty": -0.1, "revisit_penalty": -0.03},
                   mixture={"planar_share": 0.5, "planar_levels": ["low"], "planar_level_weights": None,
                            "planar_seed_range": [3, 5]})
        log = TU.run_attempt(cfg, root=str(root), vec="dummy", progress=False)
    finally:
        mp.undo()
    return {"root": root, "tmp": tmp, "log": log, "lines": lines, "calls": calls}


def test_run_attempt_writes_once_with_schedule_overrides_and_record(tiny, monkeypatch):
    root, log = tiny["root"], tiny["log"]
    out = root / "t1"
    assert sorted(os.listdir(out)) == ["checkpoints", "config.json", "final.zip", "train.json"]
    assert sorted(os.listdir(out / "checkpoints")) == ["ckpt_128_steps.zip", "ckpt_256_steps.zip"]
    raw = (out / "train.json").read_bytes()
    assert b"\r\n" not in raw and json.loads(raw.decode("utf-8")) == log
    cfg = json.loads((out / "config.json").read_bytes().decode("utf-8"))
    assert cfg["id"] == "t1" and cfg["env"]["refused_penalty"] == -0.1 and cfg["ppo"]["n_steps"] == 64
    assert log["format"] == TU.TRAIN_FORMAT and log["attempt"] == "t1" and log["config"] == cfg
    assert log["steps"] == 256 and log["ppo"]["n_steps"] == 64 and log["ppo"]["n_epochs"] == 1
    assert log["ppo"]["batch_size"] == 64 and log["ppo"]["ent_coef"] == pytest.approx(0.0)
    assert log["env"]["settings"]["refused_penalty"] == -0.1 and log["env"]["source"]["class"] == "MixedStoreys"
    assert log["env"]["source"]["planar_share"] == 0.5 and log["env"]["sensor"] == D.SENSOR_NAME
    assert "revisit_penalty" not in cfg["env"] and cfg["revisit"] == {"revisit_penalty": -0.03, "revisit_cell_m": 0.25}
    rv = log["env"]["revisit"]
    assert log["env"]["class"] == "RevisitNavEnv" and rv["revisit_penalty"] == -0.03 and rv["revisit_cell_m"] == 0.25
    assert rv["moves"] > 0 and 0 <= rv["penalised_moves"] <= rv["moves"]
    assert log["device"] == "cpu" and log["device_used"] == "cpu" and "model on cpu" in tiny["lines"][0]
    assert log["split_sha16"] == FAKE_SPLIT["sha16"]
    assert log["protocol_doc_sha16"] == T.sha16(str(tiny["tmp"] / "change5.md"))
    assert {"dr_isaac_tune.py", "dr_isaac_train.py", "dr_env.py", "dr_policies.py"} <= set(log["code_sha16"])
    assert log["code_sha16"]["dr_isaac_tune.py"] == T.sha16(TU.__file__) and log["wall_s"] >= 0
    assert log["init"]["sha16"] == T.sha16(D.PROTOCOL["e2e_isaac_ft"]["init"]) and log["init"]["unfrozen_at"] == 0
    for r in log["schedule_trace"]:
        assert r["ent_coef"] == pytest.approx(TU.schedule_value(cfg["ent_schedule"], r["t"]))
    assert [m["name"] for m in log["models"]] == ["ckpt_128", "ckpt_256", "final"]
    assert [m["steps"] for m in log["models"]] == [128, 256, 256]
    for m in log["models"]:
        assert m["sha16"] == T.sha16(m["path"]) and os.path.isfile(m["path"])
    assert set(tiny["calls"]) <= {("ta", 3), ("tb", 4)}
    assert len(tiny["lines"]) == 1 and "dr_isaac_tune run t1" in tiny["lines"][0]
    _fake_data(monkeypatch, tiny["tmp"])

    def boom(*a, **k):
        raise AssertionError("nothing may be built for an existing attempt id")
    monkeypatch.setattr(D, "make_vec", boom)
    with pytest.raises(FileExistsError):
        TU.run_attempt(_cfg(), root=str(root), vec="dummy", progress=False)


def test_run_attempt_refuses_without_the_protocol_doc_and_records_a_failure(monkeypatch, tmp_path):
    lines = _fake_data(monkeypatch, tmp_path)
    monkeypatch.setattr(D, "PROTOCOL_DOC", str(tmp_path / "missing.md"))
    with pytest.raises(FileNotFoundError, match="pre-regist"):
        TU.run_attempt(_cfg(), root=str(tmp_path / "tuning"), vec="dummy", progress=False)
    assert not (tmp_path / "tuning").exists() and not lines
    monkeypatch.setattr(D, "PROTOCOL_DOC", str(tmp_path / "change5.md"))

    def broken(*a, **k):
        raise RuntimeError("worker died")
    monkeypatch.setattr(D, "make_vec", broken)
    with pytest.raises(RuntimeError, match="worker died"):
        TU.run_attempt(_cfg(id="t2"), root=str(tmp_path / "tuning"), vec="dummy", progress=False)
    failed = json.loads((tmp_path / "tuning" / "t2" / "failed.json").read_bytes().decode("utf-8"))
    assert failed["attempt"] == "t2" and "worker died" in failed["error"] and failed["config"]["id"] == "t2"
    assert len(lines) == 1 and "FAILED" in lines[0]
    rec = TU.read_record(str(tmp_path / "tuning"))          # amendment 2: every attempt is in the record
    assert len(rec) == 1 and rec[0]["attempt"] == "t2" and rec[0]["model"] == "failed" and rec[0]["failed"] is True
    assert rec[0]["reached"] is False and "worker died" in rec[0]["error"] and rec[0]["full"] is False
    md = (tmp_path / "tuning" / "record.md").read_bytes().decode("utf-8")
    assert "| t2 | failed | n/a |" in md and "Attempts: 1 (fully validated: 0)" in md


# ------------------------------------------------------------------------------------------------ validation
def test_validate_attempt_writes_once_records_rows_and_regenerates_the_table(tiny, monkeypatch):
    lines = _fake_data(monkeypatch, tiny["tmp"])
    root = tiny["root"]
    res = TU.validate_attempt("t1", workers=1, root=str(root), limit=2, budget=30, progress=False)
    assert res["attempt"] == "t1" and res["reached"] is False and res["limit"] == 2
    assert [r["model"] for r in res["rows"]] == ["ckpt_128", "ckpt_256", "final"]
    for name in ("ckpt_128", "ckpt_256", "final"):
        for mode, det in (("det", True), ("samp", False)):
            doc = json.loads((root / "t1" / "val" / f"{name}_{mode}_first2.json").read_bytes().decode("utf-8"))
            assert doc["format"] == TU.EVAL_FORMAT and doc["attempt"] == "t1" and doc["model"]["name"] == name
            assert doc["deterministic"] is det and doc["pairs"] == ["va_s3", "vb_s4"] and len(doc["rows"]) == 2
            assert doc["arm"] == "e2e_isaac_ft" and doc["obs"] == "e2e_mask_long" and doc["budget"] == 30
            assert doc["settings"] == P.E2E_ENV["e2e_mask_long"]        # validation flies without the revisit term
            assert all("refused_sensor_mismatch" in r for r in doc["rows"]) and 0.0 <= doc["coverage"] <= 1.0
            assert doc["model"]["sha16"] == T.sha16(doc["model"]["path"])
    rec = [json.loads(x) for x in (root / "record.jsonl").read_bytes().decode("utf-8").splitlines()]
    assert len(rec) == 3 and all(r["attempt"] == "t1" and r["n_val"] == 2 and r["full"] is False for r in rec)
    assert all(r["reached"] is False and 0.0 <= r["det_coverage"] <= 1.0 and r["partial"] is False for r in rec)
    assert rec[-1]["steps"] == 256 and rec[-1]["train_wall_s"] == tiny["log"]["wall_s"]
    md = (root / "record.md").read_bytes().decode("utf-8")
    assert "| t1 | final | 256 |" in md and "0.90" in md and b"\r" not in (root / "record.md").read_bytes()
    assert max(len(x) for x in md.splitlines()) <= 120
    assert len(lines) == 1 and "dr_isaac_tune validate t1" in lines[0]
    with pytest.raises(ValueError, match="already"):
        TU.validate_attempt("t1", workers=1, root=str(root), limit=2, budget=30, progress=False)
    assert len((root / "record.jsonl").read_bytes().decode("utf-8").splitlines()) == 3
    with pytest.raises(ValueError, match="smoke"):
        TU.validate_attempt("t1", workers=1, root=TU.TUNING_OUT, limit=2)


def test_evaluate_model_refuses_a_held_out_storey_draw_before_any_flight(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no storey-draw may be loaded")
    monkeypatch.setattr(D, "held_out", lambda: (("va", 3),))
    monkeypatch.setattr(D, "cached_train_storey", boom)
    with pytest.raises(ValueError, match="held out"):
        TU.evaluate_model(_Model(lambda o, d: 0), [("vb", 4), ("va", 3)], "e2e_isaac_ft", "e2e_mask_long", True)


def test_refused_steps_are_attributed_by_a_replay_with_a_grid_fed_map(monkeypatch):
    monkeypatch.setattr(D, "held_out", lambda: ())
    east = _Model(lambda o, d: 0)                 # flies east from (1, 1) into the wall at x = 6.5 m
    args = ("e2e_isaac_ft", 0, True, 40, D.LEVEL_VAL, "e2e_mask_long")
    monkeypatch.setattr(D, "cached_train_storey", _fake_loader([]))
    seen = TU._eval_task(east, args, (0, "va", 3))
    assert seen["refused"] > 0 and seen["refused_sensor_mismatch"] == 0
    assert seen["refused_grid_online_free"] == 0 and "replay" in seen["refused_attribution"]
    monkeypatch.setattr(D, "cached_train_storey", _fake_loader([], blind=True))
    blind = TU._eval_task(east, args, (0, "va", 3))
    assert blind["refused"] > 0 and blind["refused_sensor_mismatch"] == blind["refused"]
    assert blind["refused_online_free"] == blind["refused"]
    calm = TU._eval_task(_Model(lambda o, d: 2), ("e2e_isaac_ft", 0, True, 4, D.LEVEL_VAL, "e2e_mask_long"),
                         (0, "va", 3))
    assert calm["refused"] == 0 and calm["refused_sensor_mismatch"] == 0
    assert run_e2e_is_restored()


def run_e2e_is_restored():
    import dr_policies
    return dr_policies.run_e2e.__module__ == "dr_policies" and dr_policies.watch_steps.__module__ == "dr_policies"


def test_obs_profile_e2e_mask_ms_flies_the_fine_channels(monkeypatch):
    monkeypatch.setattr(D, "held_out", lambda: ())
    monkeypatch.setattr(D, "cached_train_storey", _fake_loader([]))
    shapes = []

    def look(obs, det):
        shapes.append(np.asarray(obs["map"]).shape[0])
        return 2
    TU._eval_task(_Model(look), ("e2e_isaac_ft", 0, True, 3, D.LEVEL_VAL, "e2e_mask_ms"), (0, "va", 3))
    assert shapes and set(shapes) == {8}
    shapes.clear()
    TU._eval_task(_Model(look), ("e2e_isaac_ft", 0, True, 3, D.LEVEL_VAL, "e2e_mask_long"), (0, "va", 3))
    assert set(shapes) == {5} and run_e2e_is_restored()


# ------------------------------------------------------------------------------------------------ memory features
def test_an_e2e_mask_mem_attempt_accepts_an_e2e_mask_long_init_by_expansion_only():
    raw = {"id": "m1", "base_arm": "e2e_isaac_ft", "total_steps": 1_000_000, "seed": 0, "obs": "e2e_mask_mem"}
    cfg = TU.validate_config(raw)                                 # the base arm's init is an e2e_mask_long model
    path = TU.INIT_MODELS["e2e_mask_long"]
    ex = cfg["init_expansion"]
    assert _same(cfg["init"], path) and cfg["init_name"] == "e2e_mask_long" and _same(ex["file"], path)
    assert ex["sha16"] == T.sha16(path) and (ex["from_obs"], ex["to_obs"]) == ("e2e_mask_long", "e2e_mask_mem")
    assert ex["map_channels"] == [5, 6] and ex["vec_entries"] == [30, 39]
    assert cfg["env"] == P.E2E_ENV["e2e_mask_mem"] and cfg["env"]["memory_features"] is True
    assert cfg["actor_warmup"] == 100_000
    assert TU.validate_config(dict(raw, init=None))["init_expansion"] is None
    assert TU.validate_config(dict(raw, obs="e2e_mask_long"))["init_expansion"] is None
    with pytest.raises(ValueError, match="unlike the obs profile e2e_mask_mem"):
        TU.validate_config(dict(raw, init="e2e_mask_ms"))
    with pytest.raises(ValueError, match="unlike the obs profile e2e_mask_ms"):
        TU.validate_config(dict(raw, obs="e2e_mask_ms"))          # no expansion between other profiles
    with pytest.raises(ValueError, match="unknown key env.memory_features"):
        TU.validate_config(dict(raw, env={"memory_features": False}))
    assert "e2e_mask_mem" not in TU.INIT_MODELS                   # there is no planar model of the profile


def test_an_expanded_attempt_trains_records_its_source_validates_and_starts_the_next_one(monkeypatch, tmp_path):
    lines, root = _fake_data(monkeypatch, tmp_path), tmp_path / "tuning"
    log = TU.run_attempt(_cfg(id="mem", obs="e2e_mask_mem", env={"revisit_penalty": -0.03}, actor_warmup=128),
                         root=str(root), vec="dummy", progress=False)
    cfg = json.loads((root / "mem" / "config.json").read_bytes())
    path = TU.INIT_MODELS["e2e_mask_long"]
    ex = log["init"]["expansion"]
    assert cfg["init_expansion"]["sha16"] == ex["sha16"] == log["init"]["sha16"] == T.sha16(path)
    assert _same(ex["file"], path) and _same(cfg["init_expansion"]["file"], path)
    assert sorted(ex["parameters"].values()) == [[5, 6]] * (len(ex["parameters"]) // 2) + [[30, 39]] * (
        len(ex["parameters"]) // 2)
    assert log["init"]["unfrozen_at"] == 128 and log["env"]["class"] == "RevisitNavEnv" and log["env"]["obs"] == \
        "e2e_mask_mem"
    assert "init e2e_mask_long expanded to e2e_mask_mem" in lines[0]
    final = str(root / "mem" / "final.zip")
    m = D._load_model(final)
    assert m.observation_space["map"].shape == (6, 64, 64) and m.observation_space["vec"].shape == (39,)
    res = TU.validate_attempt("mem", workers=1, root=str(root), limit=2, budget=6, progress=False)
    assert res["n_val"] == 2 and [r["model"] for r in res["rows"]] == ["ckpt_128", "ckpt_256", "final"]
    doc = json.loads((root / "mem" / "val" / "final_det_first2.json").read_bytes())
    assert doc["obs"] == "e2e_mask_mem" and doc["settings"]["memory_features"] is True and run_e2e_is_restored()
    again = TU.validate_config(_cfg(id="mem2", obs="e2e_mask_mem", init=final))      # same profile: no expansion
    assert again["init_expansion"] is None and _same(again["init"], final)
    with pytest.raises(ValueError, match="unlike the obs profile e2e_mask_long"):
        TU.validate_config(_cfg(id="long2", init=final))


# ------------------------------------------------------------------------------------------------ import
def _protocol_run(models, steps_chosen=4_000_000):
    ck = models / "checkpoints"
    ck.mkdir(parents=True)
    for s in (1_000_000, 500_000, 1_500_000):
        (ck / f"e2e_isaac_ft_seed0_{s}_steps.zip").write_bytes(f"ck{s}".encode())
    (ck / "e2e_isaac_scratch_seed0_500000_steps.zip").write_bytes(b"other arm")
    (models / "e2e_isaac_ft_seed0.zip").write_bytes(b"final")
    log = {"format": D.TRAIN_FORMAT, "arm": "e2e_isaac_ft", "seed": 0, "steps_chosen": steps_chosen,
           "steps": 4_005_888, "n_envs": 16, "wall_s": 7200.0, "device": "cuda", "ppo": {"n_steps": 512},
           "env": {"settings": P.E2E_ENV["e2e_mask_long"]}, "protocol_doc_sha16": "p0",
           "init": {"model": "work/out/samedata/drone/models/e2e_mask_long_seed0.zip", "sha16": "i0",
                    "actor_warmup": 100_000, "unfrozen_at": 106_496},
           "split_sha16": {"val": "v0"}, "code_sha16": {"dr_isaac_train.py": "c0"}}
    (models / "e2e_isaac_ft_seed0_train.json").write_bytes(T.json_bytes(log))
    return log


def test_import_protocol_run_reads_the_train_log_and_checkpoints(monkeypatch, tmp_path):
    lines = []
    monkeypatch.setattr(TU, "_log_line", lines.append)
    models, root = tmp_path / "models", tmp_path / "tuning"
    _protocol_run(models)
    doc = TU.import_protocol_run("a1_ft4m", models_dir=str(models), root=str(root))
    assert [m["name"] for m in doc["models"]] == ["ckpt_500000", "ckpt_1000000", "ckpt_1500000", "final"]
    assert [m["steps"] for m in doc["models"]] == [500_000, 1_000_000, 1_500_000, 4_005_888]
    assert all(m["sha16"] == T.sha16(m["path"]) for m in doc["models"])
    assert doc["train_log"]["sha16"] == T.sha16(str(models / "e2e_isaac_ft_seed0_train.json"))
    assert doc["wall_s"] == 7200.0 and doc["attempt"] == "a1_ft4m" and doc["format"] == TU.IMPORT_FORMAT
    cfg = json.loads((root / "a1_ft4m" / "config.json").read_bytes().decode("utf-8"))
    assert cfg["imported"] is True and cfg["base_arm"] == "e2e_isaac_ft" and cfg["total_steps"] == 4_000_000
    assert cfg["obs"] == "e2e_mask_long" and cfg["checkpoint_every"] == 500_000 and cfg["actor_warmup"] == 100_000
    assert TU.attempt_models("a1_ft4m", str(root)) == doc["models"] and len(lines) == 1
    assert sorted(os.listdir(models)) == ["checkpoints", "e2e_isaac_ft_seed0.zip", "e2e_isaac_ft_seed0_train.json"]
    with pytest.raises(FileExistsError):
        TU.import_protocol_run("a1_ft4m", models_dir=str(models), root=str(root))
    with pytest.raises(FileNotFoundError, match="not finished"):
        TU.import_protocol_run("a1_other", models_dir=str(tmp_path / "none"), root=str(root))
    m2 = tmp_path / "models2"
    _protocol_run(m2, steps_chosen=2_000_000)
    with pytest.raises(ValueError, match="4000000"):
        TU.import_protocol_run("a1_two", models_dir=str(m2), root=str(root))
    assert not (root / "a1_other").exists() and not (root / "a1_two").exists()


# ------------------------------------------------------------------------------------------------ record and table
def _row(attempt, model, steps, det, samp, full=True):
    return {"format": TU.RECORD_FORMAT, "attempt": attempt, "model": model, "steps": steps, "n_val": 24 if full else 2,
            "full": full, "det_coverage": det, "sampled_coverage": samp, "det_success": 0.0, "sampled_success": 0.125,
            "det_refused": 0, "sampled_refused": 3, "det_refused_sensor_mismatch": 0,
            "sampled_refused_sensor_mismatch": 1, "train_wall_s": 7380.0, "eval_s": 495.0,
            "reached": bool(full and det is not None and det >= 0.9)}


def test_best_breaks_ties_to_the_later_model_and_first_takes_the_earliest_at_the_target():
    rows = [_row("a", "ckpt_256", 256, 0.5, 0.5), _row("a", "final", 256, 0.5, 0.4),
            _row("a", "ckpt_128", 128, 0.4, 0.4)]
    assert TU._best(rows)["model"] == "final"
    rows.append(_row("a", "none", 64, None, None))
    assert TU._best(rows)["model"] == "final" and TU._first_reaching(rows) is None
    hit = [_row("b", "ckpt_500000", 500_000, 0.91, 0.9), _row("b", "ckpt_1000000", 1_000_000, 0.95, 0.9),
           _row("b", "final", 1_000_000, 0.92, 0.9)]
    assert TU._first_reaching(hit)["model"] == "ckpt_500000" and TU._best(hit)["model"] == "ckpt_1000000"


def test_record_table_lists_every_row_and_the_first_model_at_the_target(tmp_path):
    rows = [_row("a1_ft4m", "ckpt_500000", 500_000, 0.21, 0.27), _row("a2_ent", "final", 2_007_040, 0.93, 0.95),
            _row("smoke", "final", 4096, 0.2, 0.2, full=False)]
    md = TU.record_table(rows)
    assert "| a1_ft4m | ckpt_500000 | 500,000 | 0.210 | 0.270 | 0.00/0.12 | 0/3 | 0/1 | 2.05 | 8.2 | 24 |" in md
    assert "First model at the target: a2_ent final" in md and "Attempts: 3" in md
    assert max(len(x) for x in md.splitlines()) <= 120
    root = tmp_path / "tuning"
    root.mkdir()
    (root / "record.jsonl").write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in rows))
    TU.main(["table", "--root", str(root)])
    assert (root / "record.md").read_bytes().decode("utf-8") == md
    TU.main(["table", "--root", str(root)])                     # the table is a view of record.jsonl: regenerated
    assert (root / "record.md").read_bytes().decode("utf-8") == md


# ------------------------------------------------------------------------------------------------ queue and CLI
def _queue_setup(tmp_path, cfg_id="q1"):
    lock = tmp_path / "pool" / "gpu.lock"
    lock.mkdir(parents=True)
    (lock / "owner.txt").write_bytes(b"Isaac RL attempt 1\n")
    path = tmp_path / "cfg.json"
    path.write_bytes(json.dumps(_cfg(id=cfg_id)).encode())
    return lock, path


def test_queue_waits_for_the_lock_checks_the_gpu_trains_releases_and_validates(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    lock, path = _queue_setup(tmp_path)
    events = []

    def sleep(s):
        events.append(("sleep", s))
        if sum(e[0] == "sleep" for e in events) == 2:          # the other job releases its lock
            (lock / "owner.txt").unlink()
            lock.rmdir()
    answers = iter([False, True])

    def gpu_check(words):
        events.append(("gpu_check", words))
        return next(answers)

    def run(cfg, root=None, device="cpu", **kw):
        events.append(("run", cfg["id"], device, (lock / "owner.txt").read_bytes().decode()))
        return {"steps": 256}

    def validate(attempt, workers=4, root=None, **kw):
        events.append(("validate", attempt, workers, lock.exists(), os.environ.get("CUDA_VISIBLE_DEVICES")))
        return {"attempt": attempt, "reached": False}

    def cuda_check(env):
        events.append(("cuda_check", env.get("CUDA_VISIBLE_DEVICES", "unset"), lock.exists()))
        return True
    res = TU.queue(str(path), workers=2, words="Isaac RL tuning q1", root=str(tmp_path / "tuning"), lock=str(lock),
                   poll_s=1, retry_s=2, sleep=sleep, gpu_check=gpu_check, run=run, validate=validate,
                   cuda_check=cuda_check)
    assert res == {"attempt": "q1", "reached": False} and not lock.exists()
    assert [e[0] for e in events] == ["cuda_check", "sleep", "sleep", "gpu_check", "sleep", "gpu_check", "run",
                                      "validate"]
    assert events[0] == ("cuda_check", "unset", True)        # checked as the training step will see it, before the wait
    assert events[1] == ("sleep", 1) and events[4] == ("sleep", 2) and events[3][1] == "Isaac RL tuning q1"
    assert events[6][1:3] == ("q1", "cuda") and events[6][3].startswith("Isaac RL tuning q1")
    assert events[7] == ("validate", "q1", 2, False, "-1")   # validation keeps CUDA_VISIBLE_DEVICES=-1


def test_queue_releases_the_lock_when_training_fails_and_refuses_a_bad_config_first(tmp_path):
    lock, path = _queue_setup(tmp_path, "q2")
    (lock / "owner.txt").unlink()
    lock.rmdir()
    events = []

    def run(cfg, **kw):
        assert lock.is_dir()
        raise RuntimeError("cuda out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        TU.queue(str(path), root=str(tmp_path / "tuning"), lock=str(lock), sleep=events.append,
                 gpu_check=lambda w: True, run=run, validate=lambda *a, **k: events.append("validate"),
                 cuda_check=lambda env: True)
    assert not lock.exists() and events == []
    bad = tmp_path / "bad.json"
    bad.write_bytes(json.dumps(_cfg(id="q3", bogus=1)).encode())
    with pytest.raises(ValueError, match="unknown key bogus"):
        TU.queue(str(bad), root=str(tmp_path / "tuning"), lock=str(lock), sleep=events.append,
                 gpu_check=lambda w: events.append("gpu") or True, run=None, validate=None,
                 cuda_check=lambda env: events.append("cuda") or True)
    assert events == [] and not lock.exists()


def test_cli_refuses_a_bad_config_and_a_limit_outside_the_smoke_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(TU, "_below_normal", lambda: None)
    bad = tmp_path / "bad.json"
    bad.write_bytes(json.dumps(_cfg(bogus=1)).encode())
    with pytest.raises(SystemExit, match="unknown key bogus"):
        TU.main(["run", "--config", str(bad), "--root", str(tmp_path / "tuning")])
    assert not (tmp_path / "tuning").exists()
    with pytest.raises(SystemExit, match="smoke"):
        TU.main(["validate", "--attempt", "t1", "--limit", "2"])
    with pytest.raises(SystemExit):
        TU.main(["import-protocol-run", "--id", "a1_ft4m", "--models-dir", str(tmp_path / "none"),
                 "--root", str(tmp_path / "tuning")])


# ------------------------------------------------------------------------------------------------ round 2
SDD = os.path.join(TU.REPO, ".superpowers", "sdd", "2026-12-21-drone-isaac-train")
CONFIGS = os.path.join(SDD, "configs")


def test_stop_rule_counts_only_validations_flown_with_the_protocol_budget(tiny, monkeypatch):
    lines = _fake_data(monkeypatch, tiny["tmp"])
    with pytest.raises(ValueError, match="budget"):
        TU.validate_attempt("t1", workers=1, root=TU.TUNING_OUT, budget=30)
    cfg_path = str(tiny["root"] / "t1" / "config.json")
    m = {"name": "final", "steps": 256, "sha16": "0" * 16}
    doc = {"coverage": 0.95, "success_share": 1.0, "refused_total": 0, "refused_sensor_mismatch_total": 0,
           "flight_s": 1.0}
    other = TU._record_row("t1", {}, {}, m, doc, doc, TU.FULL_VAL_N, None, 30, cfg_path)
    assert other["full"] is False and other["reached"] is False and other["budget"] == 30
    proto = TU._record_row("t1", {}, {}, m, doc, doc, TU.FULL_VAL_N, None, None, cfg_path)
    assert proto["full"] is True and proto["reached"] is True and proto["partial"] is False
    part = TU._record_row("t1", {}, {"partial": True}, m, doc, doc, TU.FULL_VAL_N, None, None, cfg_path)
    assert part["full"] is True and part["reached"] is True and part["partial"] is True   # partial rows may stop
    assert not lines


def test_checkpoints_of_a_failed_attempt_are_validated_and_marked_partial(tiny, monkeypatch, tmp_path):
    lines = _fake_data(monkeypatch, tmp_path)
    root = tmp_path / "tuning"

    def interrupted(model):
        raise RuntimeError("interrupted after the last checkpoint")
    monkeypatch.setattr(T, "_ppo_params", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        TU.run_attempt(_cfg(id="f1"), root=str(root), vec="dummy", progress=False)
    failed = json.loads((root / "f1" / "failed.json").read_bytes().decode("utf-8"))
    assert [m["name"] for m in failed["checkpoints"]] == ["ckpt_128", "ckpt_256"]
    assert all(m["sha16"] == T.sha16(m["path"]) for m in failed["checkpoints"])
    assert not (root / "f1" / "train.json").exists() and not (root / "f1" / "final.zip").exists()
    res = TU.validate_attempt("f1", workers=1, root=str(root), budget=30, progress=False)  # limit None, as the
    assert [r["model"] for r in res["rows"]] == ["ckpt_128", "ckpt_256"]                  # failed row (not counted)
    assert all(r["partial"] is True and r["n_val"] == 3 and r["limit"] is None for r in res["rows"])
    assert sorted(os.listdir(root / "f1" / "val")) == ["ckpt_128_det.json", "ckpt_128_samp.json",
                                                       "ckpt_256_det.json", "ckpt_256_samp.json"]
    rec = TU.read_record(str(root))
    assert [(r["model"], r["limit"]) for r in rec] == [("failed", None), ("ckpt_128", None), ("ckpt_256", None)]
    assert rec[1]["train_wall_s"] == failed["wall_s"] and "partial" in lines[-1]
    with pytest.raises(ValueError, match="already"):
        TU.validate_attempt("f1", workers=1, root=str(root), budget=30, progress=False)
    assert "| f1 | ckpt_256 (partial) |" in (root / "record.md").read_bytes().decode("utf-8")
    # a failed.json of the earlier module (no checkpoint list): the checkpoints on disk are validated
    d = root / "f2"
    (d / "checkpoints").mkdir(parents=True)
    (d / "config.json").write_bytes((root / "f1" / "config.json").read_bytes())
    (d / "checkpoints" / "ckpt_256_steps.zip").write_bytes((root / "f1" / "checkpoints" / "ckpt_256_steps.zip")
                                                          .read_bytes())
    (d / "failed.json").write_bytes(T.json_bytes({"format": TU.FAILED_FORMAT, "attempt": "f2", "wall_s": 3.0,
                                                  "error": "KeyboardInterrupt: "}))
    res2 = TU.validate_attempt("f2", workers=1, root=str(root), limit=2, budget=30, progress=False)
    assert [(r["model"], r["steps"], r["partial"]) for r in res2["rows"]] == [("ckpt_256", 256, True)]
    e = root / "f3"
    e.mkdir()
    (e / "config.json").write_bytes((root / "f1" / "config.json").read_bytes())
    (e / "failed.json").write_bytes(T.json_bytes({"format": TU.FAILED_FORMAT, "attempt": "f3", "checkpoints": []}))
    with pytest.raises(ValueError, match="no checkpoint"):
        TU.validate_attempt("f3", workers=1, root=str(root), limit=2, budget=30, progress=False)


def test_an_interrupted_protocol_run_is_imported_with_an_explicit_flag_and_validated(tiny, monkeypatch, tmp_path):
    lines = _fake_data(monkeypatch, tmp_path)
    models, root = tmp_path / "models", tmp_path / "tuning"
    (models / "checkpoints").mkdir(parents=True)
    src = tiny["root"] / "t1"
    (models / "checkpoints" / "e2e_isaac_ft_seed0_128_steps.zip").write_bytes(
        (src / "checkpoints" / "ckpt_128_steps.zip").read_bytes())
    with pytest.raises(FileNotFoundError, match="partial"):
        TU.import_protocol_run("a1_part", models_dir=str(models), root=str(root))
    doc = TU.import_protocol_run("a1_part", models_dir=str(models), root=str(root), partial=True)
    assert doc["partial"] is True and doc["train_log"] is None and doc["steps_chosen"] is None
    assert [(m["name"], m["steps"]) for m in doc["models"]] == [("ckpt_128", 128)]
    cfg = json.loads((root / "a1_part" / "config.json").read_bytes().decode("utf-8"))
    assert cfg["imported"] is True and cfg["partial"] is True and cfg["total_steps"] == 4_000_000
    assert cfg["n_envs"] == 16 and cfg["actor_warmup"] == 100_000 and cfg["ppo"]["n_steps"] == 512
    assert sorted(os.listdir(models)) == ["checkpoints"] and "partial" in lines[-1]
    res = TU.validate_attempt("a1_part", workers=1, root=str(root), limit=2, budget=30, progress=False)
    assert [(r["model"], r["partial"]) for r in res["rows"]] == [("ckpt_128", True)]
    # a final model written without its train log: imported with the step count of its own data record
    (models / "e2e_isaac_ft_seed0.zip").write_bytes((src / "final.zip").read_bytes())
    doc2 = TU.import_protocol_run("a1_part2", models_dir=str(models), root=str(root), partial=True)
    assert [(m["name"], m["steps"]) for m in doc2["models"]] == [("ckpt_128", 128), ("final", 256)]
    with pytest.raises(ValueError, match="steps"):
        TU.import_protocol_run("a1_part3", steps=3_000_000, models_dir=str(models), root=str(root), partial=True)
    m3 = tmp_path / "models3"
    _protocol_run(m3)
    with pytest.raises(ValueError, match="train log"):
        TU.import_protocol_run("a1_part4", models_dir=str(m3), root=str(root), partial=True)
    with pytest.raises(FileNotFoundError, match="nothing"):
        TU.import_protocol_run("a1_part5", models_dir=str(tmp_path / "empty"), root=str(root), partial=True)
    assert not any((root / a).exists() for a in ("a1_part3", "a1_part4", "a1_part5"))
    monkeypatch.setattr(TU, "_below_normal", lambda: None)
    TU.main(["import-protocol-run", "--id", "a1_part6", "--partial", "--models-dir", str(models),
             "--root", str(root)])
    assert json.loads((root / "a1_part6" / "import.json").read_bytes().decode("utf-8"))["partial"] is True


def test_select_model_uses_partial_rows_and_only_full_protocol_validations():
    rows = [_row("a1_ft4m", "ckpt_500000", 500_000, 0.41, 0.5),
            dict(_row("a1_ft4m", "ckpt_1000000", 1_000_000, 0.47, 0.5), partial=True),
            _row("smoke", "final", 4096, 0.99, 0.9, full=False)]
    sel = TU.select_model(rows)
    assert sel["rule"] == "user stop" and sel["row"]["model"] == "ckpt_1000000"
    md = TU.record_table(rows)
    assert "| a1_ft4m | ckpt_1000000 (partial) |" in md and max(len(x) for x in md.splitlines()) <= 120
    assert "Selection if the user stops now: a1_ft4m ckpt_1000000 (partial)" in md
    rows += [dict(_row("a2", "ckpt_500000", 500_000, 0.91, 0.9), partial=True), _row("a2", "final", 900_000, 0.97, 0.9)]
    sel = TU.select_model(rows)
    assert sel["rule"] == "first at the target"
    assert (sel["row"]["attempt"], sel["row"]["model"]) == ("a2", "ckpt_500000")
    assert TU.select_model([_row("s", "final", 64, 0.95, 0.9, full=False)]) is None
    tie = [_row("a", "ckpt_1", 1, 0.5, 0.5), _row("b", "ckpt_1", 1, 0.5, 0.5)]
    assert TU.select_model(tie)["row"]["attempt"] == "b"                      # ties go to the later row


def test_cuda_is_refused_when_torch_sees_no_gpu(monkeypatch, tmp_path):
    import torch
    lines = _fake_data(monkeypatch, tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for dev in ("cuda", "cuda:0"):
        with pytest.raises(ValueError, match="is_available"):
            TU.run_attempt(_cfg(id="c1"), root=str(tmp_path / "tuning"), device=dev, vec="dummy", progress=False)
    assert not (tmp_path / "tuning").exists() and not lines
    monkeypatch.setattr(TU, "_below_normal", lambda: None)
    path = tmp_path / "c1.json"
    path.write_bytes(json.dumps(_cfg(id="c1")).encode())
    with pytest.raises(SystemExit, match="is_available"):
        TU.main(["run", "--config", str(path), "--root", str(tmp_path / "tuning"), "--device", "cuda"])
    assert not (tmp_path / "tuning").exists()
    lock, events = tmp_path / "pool" / "gpu.lock", []
    with pytest.raises(ValueError, match="cuda"):
        TU.queue(str(path), root=str(tmp_path / "tuning"), lock=str(lock), sleep=events.append,
                 gpu_check=lambda w: events.append("gpu") or True, run=lambda *a, **k: events.append("run"),
                 validate=lambda *a, **k: events.append("validate"),
                 cuda_check=lambda env: events.append(("cuda", env.get("CUDA_VISIBLE_DEVICES", "unset"))) or False)
    assert events == [("cuda", "unset")] and not lock.exists() and not lock.parent.exists()


def test_queue_trains_in_a_child_without_cuda_visible_devices(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert "CUDA_VISIBLE_DEVICES" not in TU._train_env(os.environ)
    assert TU._train_env({"CUDA_VISIBLE_DEVICES": "0", "A": "1"}) == {"CUDA_VISIBLE_DEVICES": "0", "A": "1"}
    assert TU._train_env({"CUDA_VISIBLE_DEVICES": " ", "A": "1"}) == {"A": "1"}
    seen = []

    def runner(cmd, cwd=None, env=None):
        seen.append((cmd, cwd, env))
        return types.SimpleNamespace(returncode=len(seen) - 1)
    monkeypatch.setattr(TU, "_attempt_doc", lambda attempt, root=None: {"attempt": attempt})
    path, root = str(tmp_path / "q5.json"), str(tmp_path / "tuning")
    got = TU._run_child(path, {"id": "q5"}, root=root, device="cuda", threads=2, runner=runner)
    assert got == {"attempt": "q5"}
    cmd, cwd, env = seen[0]
    assert cmd[0] == sys.executable and _same(cmd[2], TU.__file__) and _same(cwd, TU.REPO)
    assert cmd[3:] == ["run", "--config", os.path.abspath(path), "--device", "cuda", "--root", os.path.abspath(root),
                       "--threads", "2"]
    assert "CUDA_VISIBLE_DEVICES" not in env and env["PATH"] == os.environ["PATH"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"                   # this process keeps it for the validation
    with pytest.raises(RuntimeError, match="exited with code 1"):
        TU._run_child(path, {"id": "q5"}, root=root, device="cuda", runner=runner)


def test_run_child_writes_failed_json_after_a_hard_kill(tmp_path, monkeypatch):
    """Round 2 review minor: a child killed before its own except block (no failed.json) still leaves a validatable
    attempt: _run_child writes failed.json with the checkpoints on disk, then raises."""
    logged = []
    monkeypatch.setattr(TU, "_log_line", logged.append)                # never the real LOG.md from a test
    root = str(tmp_path / "tuning")
    d = os.path.join(root, "hk1")

    def runner(cmd, cwd=None, env=None):                 # the child made its folder and one checkpoint, then died
        os.makedirs(os.path.join(d, "checkpoints"))
        with open(os.path.join(d, "config.json"), "xb") as f:
            f.write(b'{"id": "hk1", "base_arm": "e2e_isaac_ft", "init": null, "init_name": null, "total_steps": 8, '
                    b'"seed": 0}\n')
        with open(os.path.join(d, "checkpoints", "ckpt_500000_steps.zip"), "xb") as f:
            f.write(b"x")
        return types.SimpleNamespace(returncode=9)
    with pytest.raises(RuntimeError, match="exited with code 9"):
        TU._run_child(str(tmp_path / "hk1.json"), {"id": "hk1"}, root=root, device="cuda", runner=runner)
    doc = TU._attempt_doc("hk1", root)
    assert doc["partial"] is True and "code 9" in doc["error"]
    assert [m["steps"] for m in doc["models"]] == [500000] and len(logged) == 1 and "hk1 killed" in logged[0]
    with pytest.raises(RuntimeError, match="exited with code 9"):  # a second failure never overwrites failed.json
        TU._run_child(str(tmp_path / "hk1.json"), {"id": "hk1"}, root=root, device="cuda",
                      runner=lambda cmd, cwd=None, env=None: types.SimpleNamespace(returncode=9))


# ------------------------------------------------------------------------------------------------ revisit term
def _revisit_pair(penalty=-0.03, cell=0.25):
    def src():
        return D.IsaacStoreys([("ta", 3)], reuse_steps=0, loader=_fake_loader([]), held=())
    base = D.IsaacNavEnv(src())
    rev = TU.RevisitNavEnv(src(), revisit_penalty=penalty, revisit_cell_m=cell)
    o1, _ = base.reset(seed=1)
    o2, _ = rev.reset(seed=1)
    assert np.array_equal(o1["map"], o2["map"]) and np.array_equal(o1["vec"], o2["vec"])
    assert np.array_equal(rev.ep.pos, [1.0, 1.0])
    return base, rev


def _fly(base, rev, actions):
    """(revisit reward - plain reward, moved, revisit) per step; the observations must be identical."""
    out = []
    for a in actions:
        o1, r1, t1, u1, i1 = base.step(a)
        o2, r2, t2, u2, i2 = rev.step(a)
        assert np.array_equal(o1["map"], o2["map"]) and np.array_equal(o1["vec"], o2["vec"])
        assert (t1, u1, i1["moved"], i1["refused"]) == (t2, u2, i2["moved"], i2["refused"])
        assert base.ep.reward_total == rev.ep.reward_total                # the protocol's episode total is untouched
        out.append((round(r2 - r1, 12), i2["moved"], i2["revisit"]))
    return out


def test_revisit_term_fires_on_returns_only_and_leaves_the_observation_alone():
    base, rev = _revisit_pair()
    assert rev.observation_space == base.observation_space and rev.action_space == base.action_space
    new, back, still = (0.0, True, False), (-0.03, True, True), (0.0, False, False)
    assert _fly(base, rev, [0, 4, 0, 4]) == [new, back, back, back]              # a 2-cycle: every reversal
    base, rev = _revisit_pair()
    assert _fly(base, rev, [0, 2, 4, 6]) == [new, new, new, back]                # a square: back in an older cell
    base, rev = _revisit_pair()
    got = _fly(base, rev, [0] * 24)                                              # east into the wall at x 6.5 m
    assert got[:20] == [new] * 20 and got[20:] == [still] * 4                    # refused steps stay put: no term
    assert _fly(base, rev, [4]) == [back] and rev.revisits == 1
    base, rev = _revisit_pair(cell=0.5)
    assert _fly(base, rev, [0, 4, 0, 4]) == [new] * 4                            # within the cell just left: no term
    base, rev = _revisit_pair(penalty=0.0)
    assert _fly(base, rev, [0, 4, 0]) == [new, (0.0, True, True), (0.0, True, True)]
    rev.reset(seed=1)
    assert rev.revisits == 0 and rev._cells == {rev.cell_of(rev.ep.pos)}
    for bad in ({"revisit_penalty": 0.5}, {"revisit_penalty": -1.5}, {"revisit_cell_m": 0.0},
                {"revisit_cell_m": 2.5}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            TU.RevisitNavEnv(D.IsaacStoreys([("ta", 3)], loader=_fake_loader([]), held=()), **bad)


def test_revisit_keys_are_checked_and_kept_out_of_the_navenv_settings():
    cfg = TU.validate_config(_cfg(env={"revisit_penalty": -0.03, "refused_penalty": -0.1}))
    assert cfg["revisit"] == {"revisit_penalty": -0.03, "revisit_cell_m": 0.25}
    assert cfg["env"] == dict(P.E2E_ENV["e2e_mask_long"], refused_penalty=-0.1)
    assert cfg["env_overrides"] == {"revisit_penalty": -0.03, "refused_penalty": -0.1}
    assert TU.validate_config(_cfg())["revisit"] == {"revisit_penalty": 0.0, "revisit_cell_m": 0.25}
    assert TU.validate_config(_cfg(env={"revisit_cell_m": 0.5}))["revisit"]["revisit_cell_m"] == 0.5
    for env, word in (({"revisit_penalty": 0.5}, "env.revisit_penalty"), ({"revisit_penalty": -1.5}, "revisit_pen"),
                      ({"revisit_cell_m": 0.0}, "env.revisit_cell_m"), ({"revisit_cell_m": 2.5}, "revisit_cell"),
                      ({"revisit_penalty": True}, "revisit_penalty")):
        with pytest.raises(ValueError, match=word):
            TU.validate_config(_cfg(env=env))


def test_make_vec_builds_the_revisit_env_only_with_the_term_on(monkeypatch):
    calls = []
    monkeypatch.setattr(D, "make_vec", lambda *a: calls.append(a) or "plain")
    src = D.IsaacStoreys([("ta", 3)], reuse_steps=0, loader=_fake_loader([]), held=())
    kw = dict(D.ENV_SETTINGS, source=src)
    assert TU.make_vec("e2e_isaac_ft", 2, "dummy", kw, {"revisit_penalty": 0.0, "revisit_cell_m": 0.25}) == "plain"
    assert TU.make_vec("e2e_isaac_ft", 2, "dummy", kw, None) == "plain" and len(calls) == 2
    venv = TU.make_vec("e2e_isaac_ft", 2, "dummy", kw, {"revisit_penalty": -0.03, "revisit_cell_m": 0.25})
    try:
        envs = venv.venv.envs
        assert all(isinstance(e, TU.RevisitNavEnv) and e.revisit_penalty == -0.03 for e in envs)
        assert envs[0].source is not envs[1].source and len(calls) == 2
    finally:
        venv.close()


# ------------------------------------------------------------------------------------------------ round 2 configs
def test_round2_configs_follow_the_ranked_plan_and_the_placeholder_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(TU, "_below_normal", lambda: None)
    with open(os.path.join(SDD, "tuning_plan_attempts.md"), "rb") as fh:
        plan = json.loads(fh.read().decode("utf-8").split("```json\n", 1)[1].split("```", 1)[0])
    loop = TU.load_config(os.path.join(CONFIGS, "a2_loopfix.json"))
    anneal = TU.load_config(os.path.join(CONFIGS, "a2_anneal.json"))
    assert loop == plan and loop["id"] == "a2_loopfix" and loop["init"] == TU.A1_BEST
    same = {k: v for k, v in plan.items() if k not in ("id", "env", "notes")}
    assert {k: v for k, v in anneal.items() if k not in ("id", "notes")} == dict(same, actor_warmup=0)
    assert anneal["id"] == "a2_anneal" and "env" not in anneal
    for name in ("a2_loopfix.json", "a2_anneal.json"):
        with open(os.path.join(CONFIGS, name), "rb") as fh:
            raw = fh.read()
        assert b"\r" not in raw and max(len(x) for x in raw.decode("utf-8").splitlines()) <= 120
    for raw in (loop, anneal):
        for fn in (TU.resolve_init, TU.validate_config):
            with pytest.raises(ValueError, match="placeholder"):
                fn(raw)
        ok = TU.validate_config(TU.resolve_init(dict(raw, init="e2e_mask_long")))
        assert ok["init_name"] == "e2e_mask_long" and ok["total_steps"] == 4_000_000 and ok["n_envs"] == 16
    assert TU.validate_config(dict(loop, init="e2e_mask_long"))["revisit"]["revisit_penalty"] == -0.03
    assert TU.validate_config(dict(anneal, init="e2e_mask_long"))["revisit"]["revisit_penalty"] == 0.0
    with pytest.raises(SystemExit, match="placeholder"):
        TU.main(["run", "--config", os.path.join(CONFIGS, "a2_loopfix.json"), "--root", str(tmp_path / "tuning")])
    lock, events = tmp_path / "pool" / "gpu.lock", []
    with pytest.raises(SystemExit, match="placeholder"):
        TU.main(["queue", "--config", os.path.join(CONFIGS, "a2_anneal.json"), "--root", str(tmp_path / "tuning"),
                 "--lock", str(lock)])
    with pytest.raises(ValueError, match="placeholder"):
        TU.queue(os.path.join(CONFIGS, "a2_anneal.json"), root=str(tmp_path / "tuning"), lock=str(lock),
                 sleep=events.append, gpu_check=lambda w: events.append("gpu") or True,
                 cuda_check=lambda env: events.append("cuda") or True)
    assert events == [] and not (tmp_path / "tuning").exists() and not lock.parent.exists()


# ------------------------------------------------------------------------------------------------ strategy 5
NR = "e2e_mask_mem_nr"


def _mem_zip(tmp_path, name="mem.zip"):
    """An untrained model of the base arm's policy on the e2e_mask_mem spaces (the form of an a3_mem checkpoint)."""
    from stable_baselines3 import PPO
    pol = D.PROTOCOL["e2e_isaac_ft"]
    m = PPO(pol["policy"], E.NavEnv(storey=None, **P.E2E_ENV["e2e_mask_mem"]), seed=0, device="cpu",
            policy_kwargs=pol["policy_kwargs"], n_steps=64, batch_size=64)
    path = tmp_path / name
    m.save(str(path))
    return str(path)


def test_an_nr_attempt_loads_an_e2e_mask_mem_model_directly_and_expands_an_e2e_mask_long_one(tmp_path):
    assert NR in TU.OBS_PROFILES and TU.EXPANSIONS[NR] == "e2e_mask_long" and NR not in TU.INIT_MODELS
    raw = {"id": "nr1", "base_arm": "e2e_isaac_ft", "total_steps": 1_000_000, "seed": 0, "obs": NR}
    mem = _mem_zip(tmp_path)
    cfg = TU.validate_config(dict(raw, init=mem))
    assert cfg["init_expansion"] is None and _same(cfg["init"], mem) and cfg["obs"] == NR
    assert cfg["env"] == P.E2E_ENV[NR] and cfg["env"]["flag_fallback"] is True and cfg["env"]["no_reverse"] == 8
    ex = TU.validate_config(raw)["init_expansion"]               # the base arm's init: an e2e_mask_long model
    assert (ex["from_obs"], ex["to_obs"], ex["map_channels"], ex["vec_entries"]) == ("e2e_mask_long", NR, [5, 6],
                                                                                    [30, 39])
    with pytest.raises(ValueError, match=f"unlike the obs profile {NR}"):
        TU.validate_config(dict(raw, init="e2e_mask_ms"))
    for key in ("flag_fallback", "no_reverse"):                    # the rules belong to the profile, not to env
        with pytest.raises(ValueError, match=f"unknown key env.{key}"):
            TU.validate_config(dict(raw, env={key: False}))


def test_the_validation_flight_of_an_nr_attempt_shows_the_rules_to_the_policy(monkeypatch):
    monkeypatch.setattr(D, "held_out", lambda: ())
    monkeypatch.setattr(D, "cached_train_storey", _fake_loader([]))
    seen = {}
    for obs in ("e2e_mask_mem", NR):
        log = seen.setdefault(obs, [])

        def north_south(o, det, log=log):                          # a 2-cycle of a policy that ignores the mask
            log.append(np.asarray(o["vec"])[E.VEC_DIM:E.VEC_DIM + E.N_HEADINGS].copy())
            return 2 if len(log) % 2 else 6
        row = TU._eval_task(_Model(north_south), ("e2e_isaac_ft", 0, True, 12, D.LEVEL_VAL, obs), (0, "va", 3))
        assert row["refused"] == 0 and row["steps"] == 12
    # after a move north the way back (south) is masked with the profile, and after a move south north is
    assert all(f[6] == 0.0 and f.sum() >= 4 for f in seen[NR][1::2]) and all(f[2] == 0.0 for f in seen[NR][2::2])
    assert all(f[6] == 1.0 for f in seen["e2e_mask_mem"][1::2]) and all(f[2] == 1.0 for f in seen["e2e_mask_mem"])
    rows = TU.evaluate_model(_Model(lambda o, d: 2), [("va", 3)], "e2e_isaac_ft", NR, True, budget=4)
    assert len(rows) == 1 and rows[0]["steps"] == 4 and run_e2e_is_restored()


def test_an_nr_attempt_trains_from_an_e2e_mask_mem_model_and_its_logs_name_the_rules(monkeypatch, tmp_path):
    _fake_data(monkeypatch, tmp_path)
    root = tmp_path / "tuning"
    mem = _mem_zip(tmp_path)
    log = TU.run_attempt(_cfg(id="nr", obs=NR, init=mem, total_steps=128, checkpoint_every=128), root=str(root),
                         vec="dummy", progress=False)
    assert log["config"]["init_expansion"] is None and log["env"]["obs"] == NR and log["init"]["sha16"] == T.sha16(mem)
    assert log["env"]["settings"] == P.E2E_ENV[NR] and log["env"]["settings"]["no_reverse"] == 8
    final = str(root / "nr" / "final.zip")
    assert TU._zip_spaces(final, os.path.getmtime(final)) == TU._zip_spaces(mem, os.path.getmtime(mem))
    res = TU.validate_attempt("nr", workers=1, root=str(root), limit=1, budget=6, progress=False)
    assert [r["model"] for r in res["rows"]] == ["ckpt_128", "final"]
    doc = json.loads((root / "nr" / "val" / "final_det_first1.json").read_bytes())
    assert doc["obs"] == NR and doc["settings"] == P.E2E_ENV[NR] and run_e2e_is_restored()
    rows = [dict(r, full=True, limit=None, budget=None, det_coverage=0.5 + 0.1 * i)       # as if fully validated
            for i, r in enumerate(TU.read_record(str(root)))]
    assert TU.select_model(rows)["row"]["model"] == "final"


def test_the_record_note_of_an_evaluation_only_attempt_is_its_own_note():
    cfg = {"evaluation_only": True, "notes": "evaluation only, no training: x", "traps": {"share": 0.8}}
    assert TU._row_note(cfg) == {"notes": "evaluation only, no training: x"}
    trained = {"traps": {"share": 0.5, "in_steps": 60, "learn_steps": 100, "refresh": 0}, "notes": "mine"}
    assert TU._row_note(trained) == TU._trap_note(trained) and TU._row_note({"notes": "mine"}) == {}


# ------------------------------------------------------------------------------------------------ s5 review fix
RULING = "user, 22 Dec 2026: the models of a3_mem flown with e2e_mask_mem_nr count for the stop rule"


def test_rows_of_an_evaluation_only_attempt_count_only_with_the_users_ruling():
    """s5/FIX.md: an evaluation-only attempt (dr_isaac_reprofile) flies the models of a trained attempt with another
    observation profile, an evaluation method changed after the results were known. Its rows are recorded and listed,
    but they count for the stop rule and the selection only when its config holds the user's ruling."""
    trained = _row("a3_mem", "ckpt_4000000", 4_000_000, 0.82, 0.99)
    ev = dict(_row("a3nr", "ckpt_4000000", 4_000_000, 0.93, 0.99), evaluation_only=True, user_ruling=None)
    assert TU._validated(ev) and not TU._counts(ev) and TU._validated(trained) and TU._counts(trained)
    sel = TU.select_model([trained, ev])
    assert sel["rule"] == "user stop" and sel["row"]["attempt"] == "a3_mem" and TU.select_model([ev]) is None
    md = TU.record_table([trained, ev])
    assert "| a3nr | ckpt_4000000 (eval only, not counted) | 4,000,000 | 0.930 |" in md
    assert "First model at the target: none." in md and "Selection if the user stops now: a3_mem ckpt_4000000" in md
    assert max(len(x) for x in md.splitlines()) <= 120
    ruled = dict(ev, user_ruling=RULING)
    assert TU._counts(ruled)
    sel = TU.select_model([trained, ruled])
    assert sel["rule"] == "first at the target" and sel["row"]["attempt"] == "a3nr"
    assert "| a3nr | ckpt_4000000 (eval only, user ruling) |" in TU.record_table([trained, ruled])


def test_the_record_row_of_an_evaluation_only_attempt_reaches_the_target_only_with_the_users_ruling(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_bytes(b"{}\n")
    m = {"name": "final", "steps": 10, "sha16": "ab" * 8}
    doc = {"coverage": 0.95, "success_share": 1.0, "refused_total": 0, "refused_sensor_mismatch_total": 0,
           "flight_s": 1.0}
    for cfg, counted in (({"evaluation_only": True, "notes": "evaluation only, no training: x"}, False),
                         ({"evaluation_only": True, "notes": "x", "user_ruling": RULING}, True),
                         ({"notes": "trained"}, True)):
        row = TU._record_row("a", cfg, {}, m, doc, doc, TU.FULL_VAL_N, None, None, str(cfg_path))
        assert row["full"] is True and row["reached"] is counted and TU._counts(row) is counted
        assert row["evaluation_only"] is bool(cfg.get("evaluation_only"))
        assert row["user_ruling"] == cfg.get("user_ruling")
        assert TU._first_reaching([row]) == (row if counted else None)
