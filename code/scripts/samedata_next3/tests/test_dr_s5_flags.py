"""Tests of strategy 5's heading-flag rules (dr_env options flag_fallback and no_reverse) and of the profile
e2e_mask_mem_nr of dr_policies (.superpowers/sdd/2026-12-21-drone-isaac-train/s5/BUILD.md).

flag_fallback is rule A of diag5/stall.md: when no heading is free on the online map, every heading not refused at this
pose is flagged, so the mask never allows a refused heading while an untried one is left. no_reverse (diag5/pockets.md)
comes after every other rule: the heading opposite to the last successful move is unflagged when another heading is
flagged. Both are off by default. Hand-built and procedural planar storeys on the CPU; nothing is written."""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import test_dr_env as TE  # noqa: E402  (its hand-built storeys)
import dr_env as E  # noqa: E402
import dr_isaac as I  # noqa: E402
import dr_nets as N  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_world as W  # noqa: E402

NR = "e2e_mask_mem_nr"
MEM = P.E2E_ENV["e2e_mask_mem"]
FLAGS = slice(N.MASK_LO, N.MASK_HI)                       # the heading flags in vec, read by the mask
OLD = ("e2e", "e2e_shaped", "e2e_mask") + P.IL_ARMS + P.LATER + ("e2e_mask_mem",)   # the profiles before strategy 5
TINY = {"features_extractor_class": N.SmallMapExtractor,
        "features_extractor_kwargs": {"map_features": 8, "vec_features": 4}, "net_arch": {"pi": [8], "vf": [8]}}


# ------------------------------------------------------------------------------------------------ helpers
def _probs(env, obs):
    """Action probabilities of an untrained MaskedMultiInputPolicy on obs."""
    torch.manual_seed(0)
    pol = N.MaskedMultiInputPolicy(env.observation_space, env.action_space, lambda _p: 3e-4, **N.POLICY_KWARGS)
    ot, _ = pol.obs_to_tensor(obs)
    with torch.no_grad():
        return pol.get_distribution(ot).distribution.probs[0].numpy()


def _env(settings, storey=None):
    env = E.NavEnv(storey=TE.far_column() if storey is None else storey, **settings)
    env.reset()
    return env


def _blocked_own_cell(env):
    """The drone's cell stays plan-free on the true grid but not on the online map: one occupied online cell two cells
    up and right (0.23 m, below the 0.30 m threshold), as the drawn formwork walers at c038_d07_s4 (diag5/stall.md)."""
    ep = env.ep
    r, c = (int(v) for v in ep.true.world_to_cell(ep.pos))
    ep.online.state[r + 2, c + 2] = W.OCC
    ep.online._grid = None
    assert ep.true.plan_free[r, c] and not ep.online.grid().plan_free[r, c]


def _refuse_here(ep, headings):
    ep.refused_at.setdefault(E._pos_key(ep.pos), set()).update(headings)


def _post_storey():
    """Outline 10 x 6 m, a post at x 3.5 to 3.8 m and y 2 to 4 m east of the start (3, 3), a column far east."""
    return TE._storey(TE._rect(0, 0, 10, 6), [TE._sq(8.5, 3.0, 0.5)], [TE._rect(3.5, 2.0, 3.8, 4.0)],
                      start=(3.0, 3.0))


def _old_flags(ep):
    """heading_flags as it was before strategy 5 (scripts/samedata_next2/dr_env.py)."""
    G, ref = ep.online.grid(), ep.refused_here()
    return np.array([float(k not in ref and E.segment_free(G, ep.pos, ep.pos + E.STEP_M * E.HEADINGS[k]))
                     for k in range(E.N_HEADINGS)], np.float32)


# ------------------------------------------------------------------------------------------------ rule A
@pytest.mark.parametrize("name", ["mem+fallback", NR])
def test_rule_a_keeps_a_refused_heading_off_when_the_online_map_blocks_the_drone_cell(name):
    env = _env(dict(MEM, flag_fallback=True) if name == "mem+fallback" else P.E2E_ENV[name])
    _blocked_own_cell(env)
    _refuse_here(env.ep, {7})
    assert not _old_flags(env.ep).any()                   # no step is free on the online map
    f = E.heading_flags(env.ep)
    assert f.tolist() == [1.0] * 7 + [0.0]
    obs = env._obs()
    assert obs["vec"][FLAGS].tolist() == f.tolist() and _probs(env, obs)[7] < 1e-6


def test_without_rule_a_every_flag_is_zero_there_and_nothing_is_masked():
    env = _env(MEM)
    _blocked_own_cell(env)
    _refuse_here(env.ep, {7})
    assert not E.heading_flags(env.ep).any()
    assert _probs(env, env._obs())[7] > 0.05             # dr_nets' fallback: the refused heading is allowed again


def test_rule_a_flags_nothing_when_every_heading_was_refused_and_changes_nothing_while_one_is_free():
    env = _env(dict(MEM, flag_fallback=True))
    _blocked_own_cell(env)
    _refuse_here(env.ep, range(E.N_HEADINGS))
    assert not E.heading_flags(env.ep).any()
    on, off = (_env(s, TE.one_column(start=(0.45, 3.0))) for s in (dict(MEM, flag_fallback=True), MEM))
    assert E.heading_flags(on.ep).tolist() == E.heading_flags(off.ep).tolist()
    assert E.heading_flags(on.ep)[4] == 0.0 and E.heading_flags(on.ep)[0] == 1.0    # west: the outline wall


# ------------------------------------------------------------------------------------------------ no_reverse
def test_no_reverse_masks_the_way_back_while_another_heading_is_free():
    env = _env(dict(MEM, no_reverse=True))
    assert env.ep.last_move is None and E.heading_flags(env.ep).tolist() == [1.0] * 8    # no move yet
    for k in range(E.N_HEADINGS):
        obs, _r, _t, _tr, info = env.step(k)
        assert info["moved"] and env.ep.last_move == k
        want = [0.0 if j == (k + 4) % 8 else 1.0 for j in range(E.N_HEADINGS)]
        assert E.heading_flags(env.ep).tolist() == want and obs["vec"][FLAGS].tolist() == want
        assert _probs(env, obs)[(k + 4) % 8] < 1e-6
    plain = _env(MEM)
    obs, *_ = plain.step(0)
    assert obs["vec"][FLAGS].tolist() == [1.0] * 8         # without the option the way back stays open


def test_no_reverse_allows_the_way_back_when_it_is_the_only_free_heading():
    env = _env(dict(MEM, no_reverse=True))
    env.step(0)                                            # east: the way back is west
    _refuse_here(env.ep, {0, 1, 3, 5, 6, 7})
    assert E.heading_flags(env.ep).tolist() == [0, 0, 1, 0, 0, 0, 0, 0]          # north is left, west is masked
    _refuse_here(env.ep, {2})
    obs = env._obs()
    assert E.heading_flags(env.ep).tolist() == [0, 0, 0, 0, 1, 0, 0, 0]          # only west: reversing is allowed
    assert obs["vec"][FLAGS].tolist() == [0, 0, 0, 0, 1, 0, 0, 0] and _probs(env, obs)[4] > 1.0 - 1e-6


def test_a_refused_step_does_not_set_the_last_move():
    env = _env(dict(MEM, no_reverse=True), _post_storey())
    _o, _r, _t, _tr, info = env.step(6)                    # south: a move
    assert info["moved"] and env.ep.last_move == 6
    _o, _r, _t, _tr, info = env.step(0)                    # east into the post: refused
    assert info["refused"] and env.ep.last_move == 6 and env._mem.last == 0     # the memory input counts it
    f = E.heading_flags(env.ep)
    assert f[2] == 0.0 and f[0] == 0.0 and f.sum() >= 4    # the way back (north) masked, east refused here
    plain = _env(MEM, _post_storey())
    plain.step(6)
    plain.step(0)
    assert E.heading_flags(plain.ep)[2] == 1.0
    first = _env(dict(MEM, no_reverse=True), _post_storey())
    _o, _r, _t, _tr, info = first.step(0)                  # refused before any move: there is no way back yet
    assert info["refused"] and first.ep.last_move is None and E.heading_flags(first.ep)[4] == 1.0


def test_the_last_move_starts_empty_in_every_episode():
    env = _env(dict(MEM, no_reverse=True))
    env.step(0)
    assert env.ep.last_move == 0
    obs, _ = env.reset()
    assert env.ep.last_move is None and obs["vec"][FLAGS].tolist() == [1.0] * 8
    ep = E.Episode(TE.far_column(), 10, no_reverse=True)
    assert ep.last_move is None and ep.no_reverse == 1 and ep.flag_fallback is False    # True: a window of 1 move


def test_no_reverse_comes_after_rule_a():
    env = _env(P.E2E_ENV[NR])
    env.step(0)                                            # east
    _blocked_own_cell(env)
    assert E.heading_flags(env.ep).tolist() == [1, 1, 1, 1, 0, 1, 1, 1]          # rule A flags all, west is masked
    _refuse_here(env.ep, {0, 1, 2, 3, 5, 6, 7})
    assert E.heading_flags(env.ep).tolist() == [0, 0, 0, 0, 1, 0, 0, 0]          # west is the only move left


@pytest.mark.parametrize("name", ["e2e_mask_mem", NR])
def test_the_flags_follow_the_rules_at_every_step_of_a_walk(name):
    """A walk with refused steps on a procedural storey: the observed flags are the old flags, then rule A, then the
    no-reversal window (s5/FIX.md) over the poses this test tracks; the old flags alone without the options."""
    env = E.NavEnv(storey=W.make_storey(2, "mid"), **P.E2E_ENV[name])
    obs, _ = env.reset(seed=0)
    on, rng = name == NR, np.random.default_rng(1)
    window = int(P.E2E_ENV[NR]["no_reverse"])
    poses, masked, refused = [env.ep.pos.copy()], 0, 0
    for i in range(300):
        want = _old_flags(env.ep)
        if on and not want.any():
            want = np.array([0.0 if k in env.ep.refused_here() else 1.0 for k in range(8)], np.float32)
        if on and len(poses) > 1 and want.sum() > 1.0:
            recent = poses[-2:-window - 2:-1]                       # the pose left 1, 2, ... window moves ago
            age = [next((j for j, p in enumerate(recent, 1)
                         if np.hypot(*(p - env.ep.pos - E.STEP_M * E.HEADINGS[k])) < 1e-6), window + 1)
                   for k in range(8)]
            top = max(age[k] for k in range(8) if want[k] == 1.0)
            kept = np.array([float(want[k] == 1.0 and age[k] == top) for k in range(8)], np.float32)
            masked += int((kept != want).any())
            want = kept
        assert obs["vec"][FLAGS].tolist() == want.tolist() == E.heading_flags(env.ep).tolist(), i
        free = np.flatnonzero(want > 0.5)
        a = int(rng.choice(free)) if len(free) and i % 5 else int(rng.integers(8))
        obs, _r, term, trunc, info = env.step(a)
        if info["moved"]:
            poses.append(env.ep.pos.copy())
        refused += int(info["refused"])
        if term or trunc:
            break
    assert refused > 0 and (masked > 100 if on else masked == 0)


# ------------------------------------------------------------------------------------------------ defaults
@pytest.mark.parametrize("name", OLD)
def test_every_earlier_profile_keeps_both_rules_off(name):
    assert set(P.E2E_ENV) - {NR, "e2e_isaac_ft"} == set(OLD)          # e2e_isaac_ft: dr_isaac_heldout's registration
    assert "flag_fallback" not in P.E2E_ENV[name] and "no_reverse" not in P.E2E_ENV[name]
    env = _env(P.E2E_ENV[name])
    assert (env.flag_fallback, env.no_reverse, env.ep.flag_fallback, env.ep.no_reverse) == (False,) * 4


def test_both_rules_are_off_by_default_and_the_episode_tracks_the_last_move_anyway():
    env = _env({})
    env.step(2)
    assert (env.flag_fallback, env.no_reverse, env.ep.last_move) == (False, False, 2)
    ep = E.Episode(TE.far_column(), 10)
    assert (ep.flag_fallback, ep.no_reverse, ep.last_move) == (False, False, None)


# ------------------------------------------------------------------------------------------------ profile
def test_the_profile_is_e2e_mask_mem_plus_both_rules_with_the_same_spaces():
    assert P.E2E_ENV[NR] == dict(MEM, flag_fallback=True, no_reverse=8)        # a window of 8 moves (s5/FIX.md)
    a, b = E.NavEnv(storey=None, **P.E2E_ENV[NR]), E.NavEnv(storey=None, **MEM)
    assert a.observation_space == b.observation_space and a.action_space == b.action_space
    assert a.observation_space["map"].shape == (6, 64, 64) and a.observation_space["vec"].shape == (39,)


def _biased(bias):
    """A tiny MaskedMultiInputPolicy model of the e2e_mask_mem spaces whose logits are bias (zero weights)."""
    from stable_baselines3 import PPO
    m = PPO(N.MaskedMultiInputPolicy, E.NavEnv(storey=None, **MEM), seed=0, device="cpu", policy_kwargs=TINY,
            n_steps=8, batch_size=8)
    with torch.no_grad():
        m.policy.action_net.weight.zero_()
        m.policy.action_net.bias.copy_(torch.tensor(bias, dtype=torch.float32))
    return m


def _reversals(model, settings, n=150):
    """(moves straight back, of them with only the way back flagged) of a deterministic flight on far_column."""
    env = E.NavEnv(storey=TE.far_column(), **settings)
    obs, _ = env.reset(options={"budget": n})
    last, back, forced = None, 0, 0
    while not env.ep.done:
        a = int(model.predict(obs, deterministic=True)[0])
        assert obs["vec"][N.MASK_LO + a] == 1.0
        if last is not None and a == (last + 4) % 8:
            back += 1
            forced += int(obs["vec"][FLAGS].sum() == 1.0)
        obs, _r, _t, _tr, info = env.step(a)
        last = a if info["moved"] else last
    return back, forced


def test_an_e2e_mask_mem_model_flies_the_profile_and_its_mask_follows_the_rules():
    """North first, south second: with e2e_mask_mem the argmax flips between the north wall and the pose below it, with
    the profile it never moves straight back while another heading is free."""
    model = _biased([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 4.9, 0.0])
    back, forced = _reversals(model, MEM)
    assert back > 50 and forced == 0
    back, forced = _reversals(model, P.E2E_ENV[NR])
    assert back == forced
    seen = set()

    class Look:
        def predict(self, obs, deterministic=True):
            seen.add((obs["map"].shape, obs["vec"].shape))
            return model.predict(obs, deterministic=deterministic)
    res = P.run_e2e(TE.far_column(), Look(), budget=20, arm=NR)
    assert seen == {((6, 64, 64), (39,))} and res["policy"] == NR and res["steps"] == 20


def test_the_profile_is_no_policy_of_the_nav_batch(tmp_path, monkeypatch):
    """As e2e_mask_mem: dr_isaac nav flies the 40 held-out storey-draws and refuses the name before any storey, model
    file or not; a model of the profile reaches them only through dr_isaac_heldout."""
    def reached(*_a, **_k):
        raise AssertionError("nav went past its check of the policy names")
    for name in ("select_storeys", "load_storey", "_fly"):
        monkeypatch.setattr(I, name, reached)
    (tmp_path / f"{NR}_seed0.zip").write_bytes(b"stand-in")
    with pytest.raises(ValueError, match="policies must be distinct names"):
        I.nav_run("x", [NR], models_dir=str(tmp_path), root=str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="policy must be one of"):
        P.run_policy(NR, TE.far_column(), model=object(), budget=5)
    assert NR not in P.POLICIES + P.LEARNED
