"""Tests of the review fix of strategy 5's no-reversal rule (.superpowers/sdd/2026-12-21-drone-isaac-train/s5/FIX.md).

The behaviour review found that unflagging only the immediate back step lets the deterministic policy close loops of
period 4 and 6 instead (c010_d07_s5: W, SE, E, NW; c025_d09_s5: N, N, S, S in a dead-end slot three poses deep).
no_reverse is now a window of K moves (True = 1, the first rule): a heading whose step ends on the pose before one of
the last K moves is unflagged while another flagged heading ends elsewhere; when every flagged heading ends on such a
pose, only those ending on the pose left longest ago stay. Hand-built planar storeys on the CPU; nothing is written."""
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
import dr_nets as N  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_world as W  # noqa: E402

NR = "e2e_mask_mem_nr"
MEM = P.E2E_ENV["e2e_mask_mem"]
FLAGS = slice(N.MASK_LO, N.MASK_HI)
EAST, NE, NORTH, NW, WEST, SW, SOUTH, SE = range(8)


def _probs(env, obs):
    torch.manual_seed(0)
    pol = N.MaskedMultiInputPolicy(env.observation_space, env.action_space, lambda _p: 3e-4, **N.POLICY_KWARGS)
    ot, _ = pol.obs_to_tensor(obs)
    with torch.no_grad():
        return pol.get_distribution(ot).distribution.probs[0].numpy()


def _env(window, storey=None):
    env = E.NavEnv(storey=TE.far_column() if storey is None else storey, **dict(MEM, no_reverse=window))
    env.reset()
    return env


def _move(env, k):
    info = env.step(k)[4]
    assert info["moved"], k


def _only(env, free):
    """Flags as in a narrow place: every heading not in free counts as refused at the drone's pose."""
    env.ep.refused_at.setdefault(E._pos_key(env.ep.pos), set()).update(set(range(E.N_HEADINGS)) - set(free))


def _on(f):
    return [k for k in range(E.N_HEADINGS) if f[k] == 1.0]


def _old_flags(ep):
    G, ref = ep.online.grid(), ep.refused_here()
    return np.array([float(k not in ref and E.segment_free(G, ep.pos, ep.pos + E.STEP_M * E.HEADINGS[k]))
                     for k in range(E.N_HEADINGS)], np.float32)


# ------------------------------------------------------------------------------------------------ the window
@pytest.mark.parametrize("window, nw_flag", [(True, 1.0), (1, 1.0), (2, 1.0), (3, 0.0), (8, 0.0)])
def test_a_window_of_k_moves_unflags_a_return_to_the_pose_before_any_of_them(window, nw_flag):
    """c010_d07_s5: after W, SE and E the step NW ends on the start pose, the pose before the third last move. The
    immediate back step (W) is unflagged by every window, NW by a window of at least 3 moves."""
    env = _env(window)
    for k in (WEST, SE, EAST):
        _move(env, k)
    f = E.heading_flags(env.ep)
    assert f[WEST] == 0.0 and f[NW] == nw_flag and f.sum() == 6.0 + nw_flag
    obs = env._obs()
    assert obs["vec"][FLAGS].tolist() == f.tolist()
    if not nw_flag:
        assert _probs(env, obs)[NW] < 1e-6


@pytest.mark.parametrize("window, at_middle", [(True, [EAST, NE, SOUTH]), (3, [EAST, NE]), (8, [EAST, NE])])
def test_the_window_breaks_the_shuttle_of_a_slot_three_poses_deep(window, at_middle):
    """c025_d09_s5: a slot of three poses (bottom: only N free; middle: N, S, E and NE; top: only S). Back in the
    middle from the top, a window of one move leaves S, the start of the period-4 shuttle N, N, S, S; a window of three
    moves or more leaves only the ways out of the slot."""
    env = _env(window)
    _only(env, [NORTH])                                     # bottom
    _move(env, NORTH)
    _only(env, [NORTH, SOUTH, EAST, NE])                    # middle, first visit: the way back is masked
    assert _on(E.heading_flags(env.ep)) == [EAST, NE, NORTH]
    _move(env, NORTH)
    _only(env, [SOUTH])                                     # top: reversing is the only move
    assert _on(E.heading_flags(env.ep)) == [SOUTH]
    _move(env, SOUTH)
    assert _on(E.heading_flags(env.ep)) == at_middle
    obs = env._obs()
    assert _on(obs["vec"][FLAGS]) == at_middle


@pytest.mark.parametrize("window", [2, 3, 8, 30])
def test_the_pose_left_longest_ago_stays_when_every_flagged_heading_returns(window):
    """A dead end one pose wide and three poses deep, open to the east at its mouth: in and out, the drone never turns
    back towards the end (whatever the window, also one shorter than the corridor) and leaves by the mouth."""
    env = _env(window)
    _only(env, [NORTH, EAST])                               # mouth
    for _ in range(2):
        _move(env, NORTH)
        _only(env, [NORTH, SOUTH])                          # corridor
    _move(env, NORTH)
    _only(env, [SOUTH])                                     # dead end
    assert _on(E.heading_flags(env.ep)) == [SOUTH]
    for _ in range(2):
        _move(env, SOUTH)
        assert _on(E.heading_flags(env.ep)) == [SOUTH]      # N ends on the pose just left, S on an older one
    _move(env, SOUTH)
    assert _on(E.heading_flags(env.ep)) == [EAST]           # back at the mouth: the way out, not the corridor


def test_a_window_of_one_move_is_the_first_rule_at_every_step_of_a_walk():
    """True and 1 give the flags of the first rule (unflag the heading opposite to the last successful move while
    another heading is flagged), recomputed here from the last move this test tracks."""
    for window in (True, 1):
        env = E.NavEnv(storey=W.make_storey(2, "mid"), **dict(MEM, no_reverse=window))
        obs, _ = env.reset(seed=0)
        rng, last, refused = np.random.default_rng(1), None, 0
        for i in range(300):
            want = _old_flags(env.ep)
            if last is not None and want[(last + 4) % 8] == 1.0 and want.sum() > 1.0:
                want[(last + 4) % 8] = 0.0
            assert obs["vec"][FLAGS].tolist() == want.tolist() == E.heading_flags(env.ep).tolist(), (window, i)
            free = np.flatnonzero(want > 0.5)
            a = int(rng.choice(free)) if len(free) and i % 5 else int(rng.integers(8))
            obs, _r, term, trunc, info = env.step(a)
            last = a if info["moved"] else last
            refused += int(info["refused"])
            if term or trunc:
                break
        assert refused > 0


def test_the_window_is_a_count_of_moves():
    for window, want in ((False, 0), (True, 1), (0, 0), (1, 1), (8, 8), (np.int64(5), 5)):
        assert E.Episode(TE.far_column(), 10, no_reverse=window).no_reverse == want
        env = E.NavEnv(storey=None, **dict(MEM, no_reverse=window))
        assert env.no_reverse == want and env._episode_options()["no_reverse"] == want
    for bad in (-1, 1.5, "8", None):
        with pytest.raises(ValueError, match="no_reverse"):
            E.Episode(TE.far_column(), 10, no_reverse=bad)
        with pytest.raises(ValueError, match="no_reverse"):
            E.NavEnv(storey=None, **dict(MEM, no_reverse=bad))


# ------------------------------------------------------------------------------------------------ the profile
WINDOW = 8                 # s5/FIX.md: the smallest window tried that frees every loop of the review (periods 4 and 6)


def test_the_profile_flies_rule_a_and_a_window_of_eight_moves():
    assert P.E2E_ENV[NR] == dict(MEM, flag_fallback=True, no_reverse=WINDOW)
    env = E.NavEnv(storey=None, **P.E2E_ENV[NR])
    assert (env.flag_fallback, env.no_reverse) == (True, WINDOW)


# ------------------------------------------------------------------------------------------------ training flights
import dr_isaac_train as D  # noqa: E402

MODEL = os.path.join(D.OUT, "tuning", "a3_mem", "checkpoints", "ckpt_4000000_steps.zip")


def _longest_run(keys, p):
    best = cur = 0
    for i in range(p, len(keys)):
        cur = cur + 1 if keys[i] == keys[i - p] else 0
        best = max(best, cur)
    return best


@pytest.fixture(scope="module")
def a3_model():
    torch.set_num_threads(1)
    return D._load_model(MODEL)


def _fly(model, key, index, settings):
    """a3_mem ckpt_4000000 deterministic on training storey-draw index of split()["train"], as dr_isaac_tune validate
    builds a flight (the record's true grid and sensor, budget 4 x oracle steps): (metrics, poses after every step)."""
    draw, storey = D.split()["train"][index]
    rec = D.cached_train_storey(draw, storey)
    assert rec.key == key and (draw, storey) not in {tuple(p) for p in D.split()["val"]}
    env = E.NavEnv(storey=rec.storey, **settings)
    obs, _ = env.reset(options={"storey": rec.storey, "episode_kwargs": {"true": rec.true, "scan_fn": rec.scan}})
    keys = []
    while not env.ep.done:
        obs, *_ = env.step(P._action(model, obs, True))
        keys.append((round(float(env.ep.pos[0]), 6), round(float(env.ep.pos[1]), 6)))
    return env.ep.metrics(), keys


@pytest.mark.skipif(not os.path.isfile(MODEL), reason="attempt a3_mem is not on this disk")
def test_a_window_of_one_move_loops_where_the_review_found_it(a3_model):
    """The review's flight of c025_d09_s5 (training index 30) with the first rule: from step 619 the drone shuttles
    N, N, S, S in a slot three poses deep for 1,961 moves and ends with 52 of 54 columns (54 without the rule)."""
    m, keys = _fly(a3_model, "c025_d09_s5", 30, dict(P.E2E_ENV[NR], no_reverse=1))
    assert (m["columns_viewed"], m["columns_reachable"]) == (52, 54)
    assert _longest_run(keys, 4) == 1961 and _longest_run(keys, 2) < 100


@pytest.mark.skipif(not os.path.isfile(MODEL), reason="attempt a3_mem is not on this disk")
@pytest.mark.parametrize("key, index", [("c010_d07_s5", 10), ("c025_d09_s5", 30)])
def test_the_profile_flies_every_column_without_the_loops_of_the_review(a3_model, key, index):
    """With the profile both flights of the review view every reachable column (46 and 52 of 54 with the first rule)
    and no pose sequence repeats with a period of 2 to K + 1 moves for 100 steps."""
    m, keys = _fly(a3_model, key, index, P.E2E_ENV[NR])
    assert m["columns_viewed"] == m["columns_reachable"] == 54
    assert max(_longest_run(keys, p) for p in range(2, P.E2E_ENV[NR]["no_reverse"] + 2)) < 100
