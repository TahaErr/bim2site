"""Tests for dr_residual: the hybrid selector that starts at the greedy choice (addendum C change 3c)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dr_env as E  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_residual as R  # noqa: E402
from gymnasium import spaces  # noqa: E402


def _policy():
    space = spaces.Box(0.0, E.FEAT_CLIP, (E.N_CAND, E.CAND_FEATS), np.float32)
    return R.ResidualSelectorPolicy(space, spaces.Discrete(E.N_CAND), lambda _p: 1e-4, **R.POLICY_KWARGS)


def _obs(paths, finished=(), n_real=None):
    o = np.zeros((1, E.N_CAND, E.CAND_FEATS), np.float32)
    n_real = len(paths) if n_real is None else n_real
    for i, p in enumerate(paths):
        o[0, i, 0] = p / E.FEAT_SCALE_M
    for i in finished:
        o[0, i, 5] = 1.0
    o[0, n_real:, E.CAND_FEATS - 1] = 1.0
    return o


def test_untrained_residual_policy_picks_what_greedy_picks():
    pol = _policy()
    # rows come sorted by online path length (select_candidates), as here
    cases = [([1.0, 2.0, 3.0], ()), ([0.5, 1.0, 2.0], (0,)), ([1.0, 4.0, 4.5, 6.0], (0, 1)), ([1.0, 2.0], (0, 1)),
             ([2.0, 2.0, 3.0], ())]
    for paths, fin in cases:
        o = _obs(paths, fin)
        a, _ = pol.predict(o[0], deterministic=True)
        assert int(a) == P.greedy_choice(o[0])


def test_residual_policy_never_samples_padding_rows():
    torch.manual_seed(0)
    pol = _policy()
    o = torch.as_tensor(np.repeat(_obs([1.0, 1.05, 1.1]), 256, axis=0))
    acts, _v, logp = pol.forward(o)
    assert set(acts.tolist()) <= {0, 1, 2} and torch.isfinite(logp).all()


def test_residual_head_starts_at_zero():
    pol = _policy()
    assert float(pol.action_net.weight.abs().sum()) == 0.0 and float(pol.action_net.bias.abs().sum()) == 0.0


def test_hybrid_res_arm_is_wired_for_training_and_runs():
    import dr_train as T
    cfg = T.PROTOCOL["hybrid_res"]
    assert cfg["policy"] is R.ResidualSelectorPolicy and cfg["env"] == "SelectEnv"
    assert cfg["steps"] == 60_000 and cfg["n_envs"] == 5
    assert cfg["ppo"] == {"n_steps": 256, "batch_size": 256, "learning_rate": 1e-4, "ent_coef": 0.0}
    assert "hybrid_res" in P.LEARNED and "hybrid_res" in P.POLICIES
    assert P.runner("hybrid_res") is P.run_hybrid
