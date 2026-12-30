"""Tests for dr_nets: the masked policy and the small map encoder (addendum C change 3, e2e_mask arm)."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dr_env as E  # noqa: E402
import dr_nets as N  # noqa: E402
from gymnasium import spaces  # noqa: E402


def _space(dim=E.VEC_DIM + E.N_HEADINGS + 1, ch=5):
    return spaces.Dict({"map": spaces.Box(0, 255, (ch, E.MAP_CELLS, E.MAP_CELLS), np.uint8),
                        "vec": spaces.Box(-3.0, 3.0, (dim,), np.float32)})


def _policy():
    return N.MaskedMultiInputPolicy(_space(), spaces.Discrete(E.N_HEADINGS), lambda _p: 3e-4, **N.POLICY_KWARGS)


def _obs(allowed, n=64):
    vec = np.zeros((n, E.VEC_DIM + E.N_HEADINGS + 1), np.float32)
    for k in allowed:
        vec[:, E.VEC_DIM + k] = 1.0
    return {"map": torch.zeros((n, 5, E.MAP_CELLS, E.MAP_CELLS), dtype=torch.uint8), "vec": torch.as_tensor(vec)}


def test_masked_policy_samples_only_allowed_headings():
    torch.manual_seed(0)
    pol = _policy()
    acts, _v, logp = pol.forward(_obs([2, 5]))
    assert set(acts.tolist()) <= {2, 5}
    assert torch.isfinite(logp).all()


def test_masked_policy_log_prob_of_a_masked_action_is_tiny_and_entropy_finite():
    pol = _policy()
    _v, logp, ent = pol.evaluate_actions(_obs([3], n=4), torch.tensor([3, 3, 0, 0]))
    assert torch.allclose(logp[:2], torch.zeros(2), atol=1e-5)
    assert (logp[2:] < -1e6).all()
    assert torch.isfinite(ent).all()


def test_masked_policy_unmasks_all_when_every_heading_is_blocked():
    torch.manual_seed(0)
    pol = _policy()
    acts, _v, logp = pol.forward(_obs([], n=256))
    assert len(set(acts.tolist())) > 1 and torch.isfinite(logp).all()


def test_small_map_extractor_output_size():
    ext = N.SmallMapExtractor(_space())
    out = ext({"map": torch.zeros((2, 5, E.MAP_CELLS, E.MAP_CELLS)), "vec": torch.zeros((2, E.VEC_DIM + 9))})
    assert out.shape == (2, ext.features_dim)


def test_map_reaches_the_cnn_scaled_to_one():
    """Review of 21 Dec 2026 01:30: SB3 already scales uint8 image spaces to 0..1, so the extractor must not divide
    by 255 again (the first e2e_mask run fed the CNN 0..1/255)."""
    pol = _policy()
    seen = []
    pol.features_extractor.cnn.register_forward_pre_hook(lambda _m, inp: seen.append(float(inp[0].max())))
    obs = {"map": torch.full((2, 5, E.MAP_CELLS, E.MAP_CELLS), 255, dtype=torch.uint8),
           "vec": torch.zeros((2, E.VEC_DIM + E.N_HEADINGS + 1))}
    pol.forward(obs)
    assert seen and seen[0] == pytest.approx(1.0)
