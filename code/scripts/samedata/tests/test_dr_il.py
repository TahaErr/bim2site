"""Tests of dr_il.py: the greedy expert on NavEnv, DAgger data, behaviour cloning, the IL arms' wiring and the e2e_il
warm start (research synthesis A7, imitation then RL).

CPU only, smoke sizes. Data collection uses training seeds (below 1000); the expert check flies the procedural
storeys 1000 low and 1001 mid against run_greedy on the same storeys (no learned policy touches them).
"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_env as E  # noqa: E402
import dr_il as IL  # noqa: E402
import dr_nets as N  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402

MASK = P.E2E_ENV["e2e_mask"]
VEC = E.VEC_DIM + E.N_HEADINGS + 1
IL_ARMS = ("e2e_bc", "e2e_dagger", "e2e_il")


# ------------------------------------------------------------------------------------------------ storeys
def _sq(cx, cy, side):
    h = side / 2.0
    return np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]])


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _storey(outline, columns, obstacles=(), start=(1.0, 1.0), seed=-1):
    return W.Storey(outline=np.asarray(outline, float), columns=[np.asarray(c, float) for c in columns],
                    column_ids=[f"H{i:02d}" for i in range(len(columns))],
                    obstacles=[np.asarray(o, float) for o in obstacles], start=np.asarray(start, float),
                    level="hand", seed=seed)


def small_storey():
    """Outline 12 x 8 m, two columns, one wall and a short prop fence (as in test_dr_policies)."""
    props = [W.prop_polygon((6.0, y)) for y in np.arange(0.6, 3.0, 0.4)]
    wall = _rect(2.0, 6.0, 4.0, 6.25)
    return _storey(_rect(0, 0, 12, 8), [_sq(3.5, 3.5, 0.5), _sq(8.5, 4.5, 0.5)], [wall] + props,
                   start=(1.0, 1.0), seed=-2)


def tiny_storey():
    """Outline 14 x 6 m, one column 7 m from the start (short budget)."""
    return _storey(_rect(0, 0, 14, 6), [_sq(10.0, 3.0, 0.5)], start=(3.0, 3.0), seed=-6)


def _allowed(vec, a) -> bool:
    flags = np.asarray(vec)[E.VEC_DIM:E.VEC_DIM + E.N_HEADINGS] > 0.5
    return bool(flags[int(a)] or not flags.any())


def _actor(model):
    return torch.cat([p.detach().flatten().clone() for p in IL.actor_parameters(model.policy)])


def _critic(model):
    return torch.cat([p.detach().flatten().clone() for p in IL.critic_parameters(model.policy)])


# ------------------------------------------------------------------------------------------------ 1. expert
@pytest.mark.parametrize("seed,level", [(1000, "low"), (1001, "mid")])
def test_greedy_expert_matches_run_greedy_on_procedural_storeys(seed, level):
    st = W.make_storey(seed, level)
    env = E.NavEnv(storey=st, **MASK)
    obs, _ = env.reset(options={"storey": st})
    ex = IL.GreedyExpert()
    n = 0
    while not env.ep.done:
        a = ex.action(env.ep)
        assert isinstance(a, int) and 0 <= a < E.N_HEADINGS
        assert _allowed(obs["vec"], a)
        obs, _r, _te, _tr, _i = env.step(a)
        n += 1
        assert n <= env.ep.budget + 1
    m = env.ep.metrics()
    g = P.run_greedy(st)
    assert m["refused"] == 0
    assert m["success"] and m["columns_viewed"] == m["columns_reachable"]
    assert m["steps"] <= m["budget"] == g["budget"]
    assert abs(m["path_m"] - g["path_m"]) <= 0.15 * g["path_m"]


def test_expert_answer_is_stable_and_leaves_the_episode_alone():
    st = small_storey()
    env = E.NavEnv(storey=st, **MASK)
    env.reset(options={"storey": st})
    ep = env.ep
    pos, steps, state = ep.pos.copy(), ep.steps, ep.online.state.copy()
    ex = IL.GreedyExpert()
    a = ex.action(ep)
    assert ex.action(ep) == a
    assert np.array_equal(ep.pos, pos) and ep.steps == steps and np.array_equal(ep.online.state, state)
    assert ex.target is not None and ex.target["cid"] in st.column_ids


def test_expert_recovers_after_foreign_actions():
    """DAgger labelling: after steps it did not choose, the expert re-plans from the drone's pose."""
    st = small_storey()
    env = E.NavEnv(storey=st, **MASK)
    obs, _ = env.reset(options={"storey": st})
    ex = IL.GreedyExpert()
    rng = np.random.default_rng(1)
    n = 0
    while not env.ep.done:
        a = ex.action(env.ep)
        assert _allowed(obs["vec"], a)
        if n < 12:
            flags = np.flatnonzero(obs["vec"][E.VEC_DIM:E.VEC_DIM + E.N_HEADINGS] > 0.5)
            a = int(rng.choice(flags))
        obs, _r, _te, _tr, _i = env.step(a)
        n += 1
    assert ex.resyncs >= 1
    m = env.ep.metrics()
    assert m["success"] and m["columns_viewed"] == 2


def test_masked_choice_falls_back_to_the_allowed_heading_of_lowest_field_value(monkeypatch):
    st = small_storey()
    env = E.NavEnv(storey=st, **MASK)
    env.reset(options={"storey": st})
    k0 = IL.GreedyExpert().action(env.ep)
    real = E.heading_flags

    def blocked(ep):
        f = real(ep)
        f[k0] = 0.0
        return f
    monkeypatch.setattr(E, "heading_flags", blocked)
    ex = IL.GreedyExpert()
    k1 = ex.action(env.ep)
    flags = blocked(env.ep)
    assert k1 != k0 and flags[k1] == 1.0 and ex.masked == 1
    ep = env.ep
    G = ep.online.grid()
    field = E._Field.build(G, ep.pos, ex.target["xy"])
    vals = {k: field.value_at(G, ep.pos + E.STEP_M * E.HEADINGS[k]) for k in np.flatnonzero(flags)}
    assert vals[k1] == min(vals.values())


# ------------------------------------------------------------------------------------------------ 2. data
def test_collect_returns_expert_labelled_states_and_is_reproducible():
    stats = []
    d = IL.collect(2, levels=("low",), seed_range=(0, 1000), rng_seed=3, max_steps=12, stats=stats)
    assert set(d) == {"map", "vec", "action"}
    n = len(d["action"])
    assert 0 < n <= 24 and n == sum(s["samples"] for s in stats)
    assert d["map"].dtype == np.uint8 and d["map"].shape == (n, 5, E.MAP_CELLS, E.MAP_CELLS)
    assert d["vec"].dtype == np.float32 and d["vec"].shape == (n, VEC)
    assert d["action"].dtype == np.int64 and d["action"].shape == (n,)
    assert all(_allowed(v, a) for v, a in zip(d["vec"], d["action"]))
    assert [s["episode"] for s in stats] == [0, 1]
    assert all(0 <= s["storey_seed"] < 1000 and s["level"] == "low" and s["expert_share"] == 1.0 for s in stats)
    again = IL.collect(2, levels=("low",), seed_range=(0, 1000), rng_seed=3, max_steps=12)
    two = IL.collect(2, levels=("low",), seed_range=(0, 1000), rng_seed=3, max_steps=12, workers=2)
    for k in d:
        assert np.array_equal(d[k], again[k]) and np.array_equal(d[k], two[k])


def test_collect_refuses_held_out_seeds_and_a_missing_policy():
    for rng in ((0, 1001), (1000, 1050), (-1, 10)):
        with pytest.raises(ValueError):
            IL.collect(1, levels=("low",), seed_range=rng, max_steps=1)
    with pytest.raises(ValueError):
        IL.collect(1, levels=("low",), beta=0.5, max_steps=1)


class _Const:
    """Stands in for a policy: always the same heading; records the deterministic flags it was asked with."""

    def __init__(self, k):
        self.k = k
        self.flags = set()

    def predict(self, obs, deterministic=True):
        self.flags.add(deterministic)
        return np.array(self.k), None


def test_collect_with_a_policy_follows_it_and_labels_with_the_expert():
    pol = _Const(2)
    stats = []
    d = IL.collect(1, levels=("low",), policy=pol, beta=0.0, rng_seed=5, max_steps=10, stats=stats)
    s, = stats
    assert pol.flags == {False}                       # sampled actions
    assert s["expert_share"] == 0.0 and s["policy_steps"] == s["samples"] == len(d["action"])
    st = W.make_storey(s["storey_seed"], s["level"])
    env = E.NavEnv(storey=st, **MASK)
    obs, _ = env.reset(options={"storey": st})
    ex = IL.GreedyExpert()
    for i in range(len(d["action"])):                 # replay: states of the policy, labels of the expert
        assert np.array_equal(obs["map"], d["map"][i]) and np.array_equal(obs["vec"], d["vec"][i])
        assert ex.action(env.ep) == d["action"][i]
        obs, _r, _te, _tr, _i = env.step(2)


def test_data_saves_once_and_loads_back(tmp_path):
    d = {"map": np.zeros((3, 5, 64, 64), np.uint8), "vec": np.ones((3, VEC), np.float32),
         "action": np.array([0, 3, 7], np.int64)}
    p = os.path.join(str(tmp_path), "sub", "x.npz")
    IL.save_data(d, p)
    with pytest.raises(FileExistsError):
        IL.save_data(d, p)
    back = IL.load_data(p)
    assert set(back) == set(d)
    for k in d:
        assert np.array_equal(back[k], d[k]) and back[k].dtype == d[k].dtype
    assert os.path.normpath(IL.IL_DIR).replace("\\", "/").endswith("work/out/samedata/drone/il")


# ------------------------------------------------------------------------------------------------ 3. behaviour cloning
def _synthetic(n=64, seed=0):
    rng = np.random.default_rng(seed)
    vec = np.zeros((n, VEC), np.float32)
    vec[:, :8] = rng.normal(size=(n, 8))
    lab = vec[:, :8].argmax(1).astype(np.int64)
    vec[:, E.VEC_DIM:E.VEC_DIM + E.N_HEADINGS] = 1.0
    for i in range(0, n, 2):                          # half the rows: two other headings masked
        other = [k for k in range(8) if k != lab[i]]
        vec[i, E.VEC_DIM + np.array(rng.choice(other, 2, replace=False))] = 0.0
    return {"map": np.zeros((n, 5, E.MAP_CELLS, E.MAP_CELLS), np.uint8), "vec": vec, "action": lab}


def test_bc_fit_learns_a_tiny_dataset_and_leaves_the_critic_alone():
    model = IL.new_model(seed=0)
    data = _synthetic()
    crit = _critic(model)
    out = IL.bc_fit(model, data, epochs=40, lr=1e-3, batch=16)
    assert out["acc"] > 0.9
    assert out["history"][-1]["loss"] < out["history"][0]["loss"]
    assert out["n"] == 64 and len(out["history"]) == 40
    assert torch.equal(crit, _critic(model))


def test_bc_fit_refuses_a_masked_label():
    model = IL.new_model(seed=0)
    data = _synthetic(n=8)
    data["vec"][0, E.VEC_DIM + data["action"][0]] = 0.0
    with pytest.raises(ValueError):
        IL.bc_fit(model, data, epochs=1, lr=1e-3, batch=4)


# ------------------------------------------------------------------------------------------------ 4. DAgger
def test_dagger_smoke_saves_bc_and_dagger_models_and_a_log(tmp_path, monkeypatch):
    from stable_baselines3 import PPO
    seen = []
    real = IL.bc_fit

    def spy(model, data, *a, **kw):
        before = _actor(model)
        out = real(model, data, *a, **kw)
        seen.append((before, _actor(model), len(data["action"])))
        return out
    monkeypatch.setattr(IL, "bc_fit", spy)
    md, dd = os.path.join(str(tmp_path), "models"), os.path.join(str(tmp_path), "il")
    log = IL.dagger(2, 1, levels=("low",), epochs=1, batch=32, max_steps=12, out_dir=md, data_dir=dd)
    bc, dag = T.model_paths("e2e_bc", 0, md)[0], T.model_paths("e2e_dagger", 0, md)[0]
    log_path = T.model_paths("e2e_dagger", 0, md)[1]
    for p in (bc, dag, log_path, os.path.join(dd, "e2e_dagger_seed0_round0.npz"),
              os.path.join(dd, "e2e_dagger_seed0_round1.npz")):
        assert os.path.exists(p), p
    raw = open(log_path, "rb").read()
    assert b"\r\n" not in raw and json.loads(raw) == log
    assert [r["beta"] for r in log["rounds"]] == [1.0, 0.5]
    assert log["rounds"][1]["samples_total"] == seen[1][2] > seen[0][2] == log["rounds"][0]["samples"]
    assert torch.equal(seen[1][0], seen[0][1])        # round 1 refits from the BC weights
    assert set(log["code_sha16"]) == set(T.CODE) and "dr_il.py" in log["code_sha16"]
    assert log["settings"]["epochs"] == 1 and log["settings"]["env"] == json.loads(json.dumps(MASK))
    for r in log["rounds"]:
        assert 0.0 <= r["fit"]["acc"] <= 1.0 and r["fit"]["loss"] >= 0.0
    assert log["models"]["e2e_bc"]["sha16"] == T.sha16(bc) and log["models"]["e2e_dagger"]["sha16"] == T.sha16(dag)
    m_bc, m_dag = PPO.load(bc, device="cpu"), PPO.load(dag, device="cpu")
    assert isinstance(m_bc.policy, N.MaskedMultiInputPolicy) and isinstance(m_dag.policy, N.MaskedMultiInputPolicy)
    assert torch.equal(_actor(m_bc), seen[0][1]) and torch.equal(_actor(m_dag), seen[1][1])
    st = tiny_storey()
    env = E.NavEnv(storey=st, **MASK)
    obs, _ = env.reset(options={"storey": st})
    a, _ = m_dag.predict(obs, deterministic=True)
    assert 0 <= int(a) < E.N_HEADINGS and _allowed(obs["vec"], a)
    monkeypatch.setattr(IL, "collect", lambda *a, **kw: pytest.fail("collected before the output check"))
    with pytest.raises(FileExistsError):
        IL.dagger(2, 1, levels=("low",), epochs=1, batch=32, max_steps=12, out_dir=md, data_dir=dd)
    rows = T.evaluate(["e2e_bc", "e2e_dagger"], [st], seeds=(0,), models_dir=md)
    assert [r["policy"] for r in rows] == ["e2e_bc", "e2e_dagger"] and all(r["done"] for r in rows)
    import dr_twin
    monkeypatch.setattr(dr_twin, "MODELS", md)
    run, path = dr_twin.policy_runner("e2e_dagger", 0)
    assert os.path.normcase(path) == os.path.normcase(dag) and run(st)["policy"] == "e2e_dagger"


def test_cli_dagger_maps_arguments(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(IL, "dagger", lambda *a, **kw: calls.append((a, kw)) or {"rounds": []})
    IL.main(["dagger", "--rounds", "3", "--episodes", "4", "--workers", "2", "--out-dir", str(tmp_path)])
    (a, kw), = calls
    assert (a, kw["workers"], kw["out_dir"]) == ((3, 4), 2, str(tmp_path))
    assert kw["max_steps"] is None and kw["levels"] == W.LEVELS
    calls.clear()
    monkeypatch.setattr(IL, "IL_DIR", str(tmp_path))
    IL.main(["dagger", "--rounds", "2", "--episodes", "1", "--workers", "1", "--smoke"])
    (a, kw), = calls
    assert a == (2, 1) and kw["max_steps"] == IL.SMOKE_MAX_STEPS and kw["epochs"] == 1
    assert kw["levels"] == ("low",)
    assert os.path.dirname(kw["out_dir"]) == str(tmp_path) and kw["data_dir"] == kw["out_dir"]
    with pytest.raises(SystemExit):
        IL.main(["dagger", "--rounds", "2", "--episodes", "1", "--workers", "1", "--smoke", "--out-dir", T.MODELS])


# ------------------------------------------------------------------------------------------------ 5. wiring
class _FirstAllowed:
    """Fake model: checks the observation size, then takes the first allowed heading."""

    def __init__(self):
        self.seen = 0

    def predict(self, obs, deterministic=True):
        assert obs["vec"].shape == (VEC,) and obs["map"].shape[0] == 5
        self.seen += 1
        f = np.flatnonzero(obs["vec"][E.VEC_DIM:E.VEC_DIM + E.N_HEADINGS] > 0.5)
        return np.array(int(f[0]) if len(f) else 0), None


def test_il_arms_are_wired():
    for name in IL_ARMS:
        assert name in P.POLICIES and name in P.LEARNED
        assert P.E2E_ENV[name] == MASK and P.E2E_ENV[name] is not MASK
    assert MASK == dict(shaping=0.1, heading_flags=True, stop_action=False, refused_penalty=-0.05,
                        shaping_count_m=8.0, shaping_gamma=0.995, shaping_on_end=True, extra_channels=True,
                        time_feature=True)
    cfg = T.PROTOCOL["e2e_il"]
    assert cfg["steps"] == 1_500_000 and cfg["n_envs"] == 8 and cfg["env"] == "NavEnv"
    assert cfg["policy"] is N.MaskedMultiInputPolicy and cfg["policy_kwargs"] is N.POLICY_KWARGS
    assert cfg["reuse_steps"] == T.E2E_REUSE_STEPS
    assert cfg["ppo"] == {"gamma": 0.995, "gae_lambda": 0.95, "ent_coef": 0.003, "n_epochs": 4, "n_steps": 512,
                          "batch_size": 1024, "learning_rate": 1e-4, "clip_range": 0.1}
    assert cfg["init"] == "e2e_dagger" and cfg["actor_warmup"] == 100_000
    assert "dr_il.py" in T.CODE and "dr_il.py" in T.code_hashes()
    import dr_twin
    assert set(IL_ARMS) <= set(dr_twin.POLICIES)
    st = tiny_storey()
    for name in IL_ARMS:
        m = _FirstAllowed()
        res = P.run_policy(name, st, model=m, budget=6)
        assert res["policy"] == name and m.seen == res["decisions"] > 0
    env = T.make_env("e2e_il")
    assert env.action_space.n == E.N_HEADINGS and env.observation_space["map"].shape[0] == 5


def test_e2e_il_training_starts_from_the_dagger_weights_with_a_frozen_actor(tmp_path):
    from stable_baselines3 import PPO
    st = tiny_storey()
    init = IL.new_model(seed=1)
    a0, c0 = _actor(init), _critic(init)
    for sub, warm, unfrozen in (("a", None, None), ("b", 512, 512)):
        d = os.path.join(str(tmp_path), sub)
        os.makedirs(d)
        ip = os.path.join(d, "e2e_dagger_seed0.zip")
        IL.save_model(init, ip)
        log = T.train("e2e_il", 0, out_dir=d, total_steps=1024, n_envs=1, vec="dummy", env_kwargs={"storey": st},
                      progress=False, actor_warmup=warm)
        assert log["init"]["model"] == ip.replace("\\", "/") and log["init"]["sha16"] == T.sha16(ip)
        assert log["init"]["actor_warmup"] == (100_000 if warm is None else warm)
        assert log["init"]["unfrozen_at"] == unfrozen
        m = PPO.load(os.path.join(d, "e2e_il_seed0.zip"), device="cpu")
        assert torch.equal(_actor(m), a0) == (warm is None)
        assert not torch.equal(_critic(m), c0)
        assert log["ppo"]["learning_rate"] == 1e-4 and log["ppo"]["clip_range"] == 0.1


def test_e2e_il_training_needs_the_dagger_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        T.train("e2e_il", 0, out_dir=str(tmp_path), total_steps=512, n_envs=1, vec="dummy",
                env_kwargs={"storey": tiny_storey()}, progress=False)
    assert os.listdir(str(tmp_path)) == []


def test_other_arms_keep_their_training_settings():
    assert "init" not in T.PROTOCOL["e2e_mask"] and "actor_warmup" not in T.PROTOCOL["e2e_mask"]
    for name in ("hybrid", "e2e", "e2e_shaped", "hybrid_res"):
        assert "init" not in T.PROTOCOL[name]
    assert math.isclose(T.PROTOCOL["e2e_mask"]["ppo"]["ent_coef"], 0.01)
