"""Tests of the memory features (dr_env.NavEnv's memory_features, profile e2e_mask_mem) and of the weight expansion that
starts an e2e_mask_mem attempt from an e2e_mask_long model (dr_nets.expand_state, dr_isaac_tune.load_expanded_weights).

Everything flies hand-built or procedural planar storeys on the CPU and writes nothing."""
import collections
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_env as E  # noqa: E402
import dr_isaac as I  # noqa: E402
import dr_isaac_tune as TU  # noqa: E402
import dr_nets as N  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402

LONG, MEM = P.E2E_ENV["e2e_mask_long"], P.E2E_ENV["e2e_mask_mem"]
V0 = E.VEC_DIM + E.N_HEADINGS + 1          # 30: the entries of e2e_mask_long; its last one is the time feature


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _hand(columns, start, size=(14, 6)):
    return W.Storey(outline=_rect(0, 0, *size), columns=[_rect(x - .25, y - .25, x + .25, y + .25) for x, y in columns],
                    column_ids=[f"H{i:02d}" for i in range(len(columns))], obstacles=[],
                    start=np.asarray(start, float), level="hand", seed=-1)


def _far():
    """One column 7 m from the start (3, 3): steps near the start make no view."""
    return _hand([(10.0, 3.0)], (3.0, 3.0))


def _cell(v):
    return math.floor(v / 0.25 + 1e-9)


def _value(c):
    return min(255, round(32 * math.log2(1 + c)))


def _brute_window(ep):
    """The visit-count channel from the whole trail, one window cell at a time."""
    n = collections.Counter((_cell(x), _cell(y)) for x, y in ep.trail)
    out = np.zeros((64, 64), np.uint8)
    cx = [_cell(ep.pos[0] - 8.0 + (i + 0.5) * 0.25) for i in range(64)]
    cy = [_cell(ep.pos[1] - 8.0 + (i + 0.5) * 0.25) for i in range(64)]
    for r in range(64):
        for c in range(64):
            k = n.get((cx[c], cy[r]))
            if k:
                out[r, c] = _value(k)
    return out


# ------------------------------------------------------------------------------------------------ profile and spaces
def test_profile_adds_one_channel_and_nine_entries_at_the_end():
    assert MEM == dict(LONG, memory_features=True) and "memory_features" not in LONG
    env = E.NavEnv(storey=_far(), **MEM)
    assert env.observation_space["map"].shape == (6, 64, 64) and env.observation_space["vec"].shape == (39,)
    assert env.action_space.n == 8 and E.NavEnv(storey=_far()).memory_features is False
    obs, _ = env.reset()
    assert env.observation_space.contains(obs) and obs["map"].dtype == np.uint8 and obs["vec"].dtype == np.float32
    ms = E.NavEnv(storey=_far(), **P.E2E_ENV["e2e_mask_ms"], memory_features=True)
    assert ms.reset()[0]["map"].shape == (9, 64, 64)


def test_with_the_option_the_first_inputs_rewards_and_flags_stay_those_without_it():
    st = W.make_storey(2, "mid")
    a, b = E.NavEnv(storey=st, **LONG), E.NavEnv(storey=st, **MEM)
    oa, ob = a.reset()[0], b.reset()[0]
    for k in np.random.default_rng(0).integers(8, size=150):
        assert np.array_equal(oa["map"], ob["map"][:5]) and np.array_equal(oa["vec"], ob["vec"][:V0])
        oa, *ra = a.step(k)
        ob, *rb = b.step(k)
        assert ra == rb


# ------------------------------------------------------------------------------------------------ visit counts
@pytest.mark.parametrize("seed,level", [(2, "mid"), (5, "high")])
def test_counts_and_window_match_a_recount_after_random_steps_with_refusals(seed, level):
    env = E.NavEnv(storey=W.make_storey(seed, level), **MEM)
    obs, _ = env.reset(options={"budget": 10_000})
    rng = np.random.default_rng(seed)
    for i in range(260):
        assert np.array_equal(obs["map"][5], _brute_window(env.ep))
        free = np.flatnonzero(obs["vec"][E.VEC_DIM:E.VEC_DIM + 8] > 0.5)
        blocked = np.setdiff1d(np.arange(8), free)                       # some steps into obstacles, on purpose
        obs, *_ = env.step(int(rng.choice(blocked if len(blocked) and rng.random() < 0.3 else free)))
    assert env.ep.refused > 5 and env.ep.moves > 100
    assert env._mem.count.sum() == len(env.ep.trail) and env._mem.count.max() > 1


def test_count_values_and_the_place_of_the_drones_cell():
    assert E._COUNT_VALUE.tolist() == [_value(c) for c in range(256)]
    assert E._COUNT_VALUE[:4].tolist() == [0, 32, 51, 64] and E._COUNT_VALUE[247] == 255
    env = E.NavEnv(storey=_far(), **MEM)                                 # start (3.05, 3.05): 0.05 m into its cell
    obs, _ = env.reset(options={"budget": 10_000})
    assert np.argwhere(obs["map"][5]).tolist() == [[32, 32]] and obs["map"][5].max() == 32
    for _ in range(3):
        for k in (0, 4):                                                 # east and back
            obs, *_ = env.step(k)
    assert obs["map"][5][32, 32] == _value(4) and obs["map"][5][32, 33] == _value(3)
    for _ in range(600):
        for k in (0, 4):
            obs, *_ = env.step(k)
    assert obs["map"][5][32, 32] == 255 and np.count_nonzero(obs["map"][5]) == 2


def test_a_forced_two_cycle_never_repeats_an_observation():
    env = E.NavEnv(storey=_far(), **MEM)
    old = E.NavEnv(storey=_far(), **LONG)
    obs, _ = env.reset(options={"budget": 2560})
    old_obs, _ = old.reset(options={"budget": 2560})
    full, memory, before = [], [], []
    for i in range(200):
        full.append(obs["map"].tobytes() + obs["vec"].tobytes())
        memory.append(obs["map"].tobytes() + np.delete(obs["vec"], V0 - 1).tobytes())       # without the time feature
        before.append(old_obs["map"].tobytes() + np.delete(old_obs["vec"], V0 - 1).tobytes())
        obs, *_ = env.step(4 * (i % 2))
        old_obs, *_ = old.step(4 * (i % 2))
    assert env.ep.refused == 0 and len(set(map(tuple, np.round(env.ep.trail, 6)))) == 2
    assert len(set(full)) == 200 and len(set(memory)) == 200
    assert len(set(before)) < 10                                         # the problem: only the time feature changes


# ------------------------------------------------------------------------------------------------ heading and stall
def test_last_heading_is_the_last_move_action_refused_or_not():
    env = E.NavEnv(storey=_hand([(5.0, 3.0)], (0.45, 3.0), (10, 6)), **MEM)
    obs, _ = env.reset()
    assert not obs["vec"][V0:V0 + 8].any()
    for k, refused in ((4, True), (2, False), (4, True), (1, False)):    # west of the start is the outline
        obs, _r, _t, _tr, info = env.step(k)
        assert info["refused"] is refused and obs["vec"][V0:V0 + 8].tolist() == np.eye(8)[k].tolist()
    assert not env.reset()[0]["vec"][V0:].any()                          # a new episode starts without memory


def test_stall_clock_counts_steps_since_the_last_first_view():
    env = E.NavEnv(storey=_hand([(5.0, 3.0)], (0.45, 3.0), (10, 6)), **MEM)
    obs, _ = env.reset(options={"budget": 2560})
    assert obs["vec"][-1] == 0.0
    obs, *_ = env.step(4)                                                # a refused step is a step
    assert env.ep.refused == 1 and obs["vec"][-1] == pytest.approx(1 / 200)
    first = None
    for i in range(40):
        obs, _r, _t, _tr, info = env.step(0 if i < 7 else 2)
        if info["new_views"] and first is None:
            first = env.ep.steps
        assert obs["vec"][-1] == pytest.approx((env.ep.steps - (first or 0)) / 200)
        if len(env.ep.views["H00"]) > 1:
            break
    assert first and len(env.ep.views["H00"]) == 2 and obs["vec"][-1] > 0.0    # a second view does not reset it


def test_stall_clock_ignores_unreachable_columns_and_stops_at_one():
    env = E.NavEnv(storey=_hand([(5.0, 3.0)], (0.45, 3.0), (10, 6)), **MEM)
    env.reset(options={"budget": 2560})
    env.ep.reachable["H00"] = False
    for i in range(210):
        obs, *_ = env.step(0 if i < 8 else 4 * (i % 2))
        assert obs["vec"][-1] == pytest.approx(min(1.0, env.ep.steps / 200))
    assert env.ep.views["H00"] and obs["vec"][-1] == 1.0


# ------------------------------------------------------------------------------------------------ expansion
def _model(profile, storey, **kw):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    venv = DummyVecEnv([lambda: E.NavEnv(storey=storey, **P.E2E_ENV[profile])])
    return PPO(N.MaskedMultiInputPolicy, venv, policy_kwargs=N.POLICY_KWARGS, n_steps=64, batch_size=64, n_epochs=1,
               seed=0, device="cpu", **kw)


def _expansion(path=TU.INIT_MODELS["e2e_mask_long"]):
    return {"file": path, "sha16": T.sha16(path)}


@pytest.fixture(scope="module")
def observations():
    """50 observations of a random flight with the memory features, some with refused steps and repeated cells."""
    env = E.NavEnv(storey=W.make_storey(2, "mid"), **MEM)
    obs, _ = env.reset()
    rng, out = np.random.default_rng(1), []
    for i in range(200):
        obs, *_ = env.step(int(rng.integers(8)))
        if i % 4 == 3:
            out.append(obs)
    assert len(out) == 50 and max(o["map"][5].max() for o in out) >= 64 and out[-1]["vec"][-1] > 0
    return {k: np.stack([o[k] for o in out]) for k in ("map", "vec")}


def test_expanded_weights_give_the_sources_logits_and_value_and_then_learn(observations):
    import torch
    from stable_baselines3 import PPO
    path = TU.INIT_MODELS["e2e_mask_long"]
    src = PPO.load(path, device="cpu")
    new = _model("e2e_mask_mem", W.make_storey(2, "mid"))
    grown = TU.load_expanded_weights(new, _expansion())
    assert {k.split(".", 1)[1]: v for k, v in grown.items()} == {"cnn.0.weight": [5, 6], "mlp.0.weight": [30, 39]}
    assert not new.policy.optimizer.state                                # fresh optimizer
    with torch.no_grad():
        big = {k: torch.as_tensor(v) for k, v in observations.items()}
        small = {"map": big["map"][:, :5], "vec": big["vec"][:, :V0]}
        a, b = src.policy.get_distribution(small).distribution, new.policy.get_distribution(big).distribution
        assert torch.allclose(a.logits, b.logits, rtol=0, atol=1e-5) and torch.allclose(a.probs, b.probs, atol=1e-6)
        assert (a.probs > 0.0).sum() > 100                               # the comparison is not of masked actions only
        assert torch.allclose(src.policy.predict_values(small), new.policy.predict_values(big), rtol=0, atol=1e-5)
    acts = new.predict(observations, deterministic=True)[0]
    assert np.array_equal(acts, src.predict({k: v.numpy() for k, v in small.items()}, deterministic=True)[0])
    ex = new.policy.features_extractor
    assert not ex.cnn[0].weight[:, 5:].any() and not ex.mlp[0].weight[:, V0:].any()
    new.learn(64)                                                        # one rollout, one PPO update
    assert ex.cnn[0].weight[:, 5].abs().max() > 0
    assert (ex.mlp[0].weight[:, V0:].abs().amax(0) > 0).sum() >= 8       # the headings flown and the stall clock
    assert ex is new.policy.vf_features_extractor                        # one extractor: the critic gets them too


def test_expansion_refuses_a_changed_file_and_any_other_difference():
    new = _model("e2e_mask_mem", _far())
    with pytest.raises(ValueError, match="sha16"):
        TU.load_expanded_weights(new, dict(_expansion(), sha16="0" * 16))
    state = new.policy.state_dict()
    same, grown = N.expand_state(state, state)
    assert grown == {} and all((same[k] == v).all() for k, v in state.items())
    wide = dict(state, **{"action_net.weight": state["action_net.weight"][:, :-1]})
    with pytest.raises(ValueError, match="action_net.weight has shape"):
        N.expand_state(wide, state)
    with pytest.raises(ValueError, match="different parameters"):
        N.expand_state({k: v for k, v in state.items() if k != "action_net.bias"}, state)
    small = _model("e2e_mask_long", _far()).policy.state_dict()
    with pytest.raises(ValueError, match="only new inputs at the end"):
        N.expand_state(state, small)                                     # fewer inputs is no expansion


def test_run_e2e_flies_the_profile():
    shapes = set()

    class Look:
        def predict(self, obs, deterministic=True):
            shapes.add((obs["map"].shape, obs["vec"].shape))
            return np.array([0]), None
    res = P.run_e2e(_far(), Look(), budget=5, arm="e2e_mask_mem")
    assert shapes == {((6, 64, 64), (39,))} and res["policy"] == "e2e_mask_mem" and res["steps"] == 5


def test_the_profile_is_no_policy_of_the_nav_batch(tmp_path, monkeypatch):
    """dr_isaac nav flies the 40 held-out storey-draws; a model of the profile may reach them only through the one-shot
    tool dr_isaac_heldout, under its own name. nav refuses the name before it selects a storey, model file or not."""
    def reached(*_a, **_k):
        raise AssertionError("nav went past its check of the policy names")
    for name in ("select_storeys", "load_storey", "_fly"):
        monkeypatch.setattr(I, name, reached)
    (tmp_path / "e2e_mask_mem_seed0.zip").write_bytes(b"stand-in")
    with pytest.raises(ValueError, match="policies must be distinct names"):
        I.nav_run("x", ["e2e_mask_mem"], models_dir=str(tmp_path), root=str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="policy must be one of"):
        P.run_policy("e2e_mask_mem", _far(), model=object(), budget=5)
    assert "e2e_mask_mem" not in P.POLICIES + P.LEARNED
