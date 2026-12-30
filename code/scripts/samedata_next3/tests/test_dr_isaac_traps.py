"""Tests of dr_isaac_traps.py and the "traps" config of dr_isaac_tune.py (trap-state resets, attempt a4_traps).

Trap detection on synthetic trails, the library's guard, the hand-over state against the real flight (hand-built planar
storeys and one real training storey-draw), the rewards after the hand-over, the learning cap, the reset share, the
configuration, a small attempt with a refresh, and the identity with scripts/samedata_next when traps are absent.
Everything is written under tmp_path; LOG.md is never written (conftest.py). Of the real storey-draws only training ones
are loaded."""
import collections
import json
import os
import subprocess
import sys

import numpy as np
import pytest

NEXT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(NEXT))
sys.path.insert(0, NEXT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dr_env as E  # noqa: E402
import dr_isaac_train as D  # noqa: E402
import dr_isaac_traps as X  # noqa: E402
import dr_isaac_tune as TU  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import test_dr_isaac_tune as H  # noqa: E402  (the hand-built storeys and the fake split of the tuning tests)

TRAPS = {"share": 0.4, "in_steps": 40, "learn_steps": 100, "refresh": 0}


def _walk(n, seed=0):
    """n poses that never repeat."""
    return [(10.0 + 0.25 * i, float(seed)) for i in range(n)]


def _cycle(p, n):
    return [(0.25 * (i % p), -1.0) for i in range(n)]


# ------------------------------------------------------------------------------------------------ detection
@pytest.mark.parametrize("period", [2, 6, 20])
def test_a_cycle_is_a_trap_from_its_first_pose(period):
    keys = _walk(50) + _cycle(period, 130)
    assert X.find_cycle(keys) == (50, period)
    got = X.trap_of(keys, last_first=31, missing=2, finished=False, budget_end=False)
    assert got == {"status": "cycle", "trap_step": 50, "period": period}


def test_short_left_and_long_cycles_are_no_trap():
    assert X.find_cycle(_walk(50) + _cycle(2, 100)) is None                    # 99 moves in the cycle
    assert X.find_cycle(_walk(50) + _cycle(2, 101)) == (50, 2)                 # 100 moves
    assert X.find_cycle(_cycle(2, 130) + _walk(5)) is None                     # the flight left it
    assert X.find_cycle(_walk(50) + _cycle(21, 300)) is None                   # period above 20
    assert X.find_cycle([(1.0, 1.0)] * 150) == (0, 1)                          # refused steps stay at one pose


def test_a_stall_without_a_cycle_starts_at_the_last_first_view():
    keys = _walk(900)
    assert X.trap_of(keys, 310, 3, False, True) == {"status": "stall", "trap_step": 310, "period": None}
    # still finding columns when the budget ended: no trap; finished and fully viewed flights: no trap
    assert X.trap_of(keys, 899 - X.STALL_STEPS + 1, 3, False, True)["status"] == "no_trap"
    assert X.trap_of(keys, 880, 0, True, False) == {"status": "finished", "trap_step": None, "period": None}
    assert X.trap_of(_walk(50) + _cycle(2, 400), 20, 0, False, False)["status"] == "all_viewed"


# ------------------------------------------------------------------------------------------------ library
def _script(actions, tail):
    """A policy that flies actions and then repeats tail."""
    n = [0]

    def fn(_obs, _det):
        i = n[0]
        n[0] += 1
        return actions[i] if i < len(actions) else tail[(i - len(actions)) % len(tail)]
    return H._Model(fn)


LEAD = [0, 0, 1, 2, 2, 3, 4, 6, 6, 0, 0, 0, 2, 2, 2, 4, 4, 5, 6, 0]          # hand storey: free moves from (1, 1)


def _hand_library(monkeypatch, tmp_path, in_steps=40, obs="e2e_mask_mem", lead=LEAD * 5, tail=(2, 6)):
    H._fake_data(monkeypatch, tmp_path)
    monkeypatch.setattr(E, "oracle_steps", lambda st: 200)                     # a budget of 800 steps
    models = {}

    def load(path):
        return models.setdefault(path, _script(lead, tail))
    monkeypatch.setattr(D, "_load_model", load)
    path = tmp_path / "policy.zip"
    path.write_bytes(b"model")
    # one storey at a time: the scripted policy counts its own steps
    rows, doc = [], None
    for i, pair in enumerate(H.FAKE_SPLIT["train"]):
        models.clear()
        X._WORKER.update(path=None, model=None)
        doc = X.build_library(str(path), [pair], obs, in_steps, str(tmp_path / f"lib{i}"), 0, workers=1)
        rows += doc["flights"]
    return dict(doc, flights=rows)


def test_a_library_flight_records_the_trap_and_never_takes_other_storey_draws(monkeypatch, tmp_path):
    lib = _hand_library(monkeypatch, tmp_path)
    assert [r["key"] for r in lib["flights"]] == ["ta_s3", "tb_s4"]
    for r in lib["flights"]:
        assert r["status"] == "cycle" and r["period"] == 2 and r["trap_step"] >= len(LEAD * 5) - 2
        assert r["steps_flown"] == r["trap_step"] + X.CYCLE_MOVES + X.AFTER_STEPS          # cut 150 after detection
        assert len(r["actions"]) == r["trap_step"] + 40 and set(r["actions"]) <= set("01234567")
        assert 0.0 <= r["coverage_at_trap"] < 1.0 and r["snapshots"]["steps"][0] <= max(0, r["trap_step"] - X.BEFORE)
        assert T.sha16(r["snapshots"]["file"]) == r["snapshots"]["sha16"]
    assert lib["model"]["sha16"] == T.sha16(str(tmp_path / "policy.zip")) and lib["set"] == "train"
    on_disk = json.loads((tmp_path / "lib0" / "traps_0.json").read_bytes())
    assert on_disk["flights"][0]["key"] == "ta_s3" and on_disk["counts"] == {"cycle": 1}
    # the coverage of a flight that was cut is a lower bound, and named so
    row = on_disk["flights"][0]
    assert row["cut"] is True and on_disk["n_cut"] == 1 and "coverage" not in row and "coverage" not in on_disk
    assert row["coverage_at_cut"] == on_disk["coverage_at_cut"] == row["columns_viewed"] / row["columns_reachable"]
    assert "lower bound" in on_disk["coverage_term"] and "left_cycles" in on_disk["coverage_term"]
    assert X.library_index(lib)["ta_s3"]["columns_viewed"] == row["columns_viewed"]
    with pytest.raises(FileExistsError):
        X.build_library(str(tmp_path / "policy.zip"), [("ta", 3)], "e2e_mask_mem", 40, str(tmp_path / "lib0"), 0, 1)
    for bad in (("va", 3), ("zz", 9)):
        with pytest.raises(ValueError, match="training storey-draw"):
            X.build_library(str(tmp_path / "policy.zip"), [("ta", 3), bad], "e2e_mask_mem", 40, str(tmp_path / "x"), 0,
                            1)
        with pytest.raises(ValueError, match="training storey-draw"):
            X.library_index(dict(lib, flights=[dict(lib["flights"][0], key=D.pair_key(bad))]))


def test_a_stalled_flight_is_flown_to_the_budget_end_and_not_marked_as_cut(monkeypatch, tmp_path):
    lib = _hand_library(monkeypatch, tmp_path, tail=[2] * 11 + [6] * 11)             # period 22: no cycle by the rule
    for r in lib["flights"]:
        assert r["status"] == "stall" and r["cut"] is False and r["steps_flown"] == r["budget"] == 800
    assert lib["n_cut"] == 0


def test_the_real_validation_and_held_out_storey_draws_are_refused_before_any_flight(tmp_path):
    sp = D.split()
    for pair in (sp["val"][0], sp["val"][-1], sp["test"][0], sp["test"][-1]):
        with pytest.raises(ValueError, match="training storey-draw"):
            X.build_library(str(tmp_path / "none.zip"), [sp["train"][0], pair], "e2e_mask_mem", 40, str(tmp_path / "l"),
                            0, 1)
    assert not (tmp_path / "l").exists()


# ------------------------------------------------------------------------------------------------ hand-over
def _state(env):
    """Everything an environment's future depends on, in comparable form."""
    ep = env.ep
    out = {k: v for k, v in vars(ep).items() if k not in ("storey", "true", "scan_fn", "cands", "online", "_own",
                                                          "start_parts", "last_parts", "polys")}
    out["trail"], out["centres"] = np.array(ep.trail), ep.centres
    out["views"] = {c: np.array(v) for c, v in ep.views.items()}
    out["online"] = (ep.online.state, ep.online.prior, ep.online.grid().occ, ep.online.grid().dist)
    out["phi"], out["pending"] = env._phi, env._pending
    out["cells"] = (env._cells, env._cell, env.revisits)
    m = env._mem
    out["mem"] = None if m is None else (m.count, m.value, m.last, m.first_step, m._viewed, m._n_trail, m._n_log)
    return out


def _equal(a, b, where=""):
    assert type(a) is type(b), where
    if isinstance(a, dict):
        assert set(a) == set(b), where
        for k in a:
            _equal(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _equal(x, y, f"{where}[{i}]")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), where
    else:
        assert a == b, where


def _check_hand_over(rec, trap, obs_profile, steps, n_next=50):
    """At each step of steps: the restored state (snapshot and short replay) and the state of a replay from the start
    equal the real flight's, as do the next n_next transitions under the same actions."""
    kw = dict(P.E2E_ENV[obs_profile])

    class Source:
        used = 0

        def __call__(self, rng):
            return rec
    rng = np.random.default_rng(3)
    for h in steps:
        real = TU.RevisitNavEnv(Source(), revisit_penalty=-0.03, **kw)
        obs, _ = real.reset(seed=0)
        for a in trap["actions"][:h]:
            obs, *_ = real.step(a)
        envs = []
        for t in (trap, dict(trap, snapshots=None)):
            env = X.TrapNavEnv(Source(), share=1.0 - 1e-12, learn_steps=2000, revisit_penalty=-0.03, **kw)
            env.set_traps({rec.key: dict(t, lo=h, hi=h)})
            got, info = env.reset(seed=0)
            assert info["trap_start"] == h
            _equal(got, obs, f"obs {h}")
            _equal(_state(env), _state(real), f"state {h}")
            envs.append(env)
        for i in range(n_next):
            free = np.flatnonzero(E.heading_flags(real.ep) > 0.5)
            a = int(rng.choice(free)) if len(free) and i % 7 else int(rng.integers(8))      # some refused steps too
            want = real.step(a)
            for env in envs:
                got = env.step(a)
                _equal(got[0], want[0], f"obs {h}+{i}")
                assert got[1:4] == want[1:4], (h, i)
            if want[2] or want[3]:
                break


@pytest.mark.parametrize("obs", ["e2e_mask_mem", "e2e_mask_long", "e2e_mask_mem_nr"])
def test_the_hand_over_state_equals_the_real_flight(monkeypatch, tmp_path, obs):
    lib = _hand_library(monkeypatch, tmp_path, obs=obs)
    index = X.library_index(lib)
    for pair in H.FAKE_SPLIT["train"]:
        rec = D.cached_train_storey(*pair)
        t = index[rec.key]
        assert t["lo"] == t["trap_step"] - X.BEFORE and t["hi"] == t["trap_step"] + 40
        _check_hand_over(rec, t, obs, [t["lo"], t["trap_step"] - 9, t["trap_step"] + 13, t["hi"]])


def test_the_hand_over_state_equals_the_real_flight_on_a_training_storey_draw(tmp_path):
    pair = D.split()["train"][40]
    lib = X.build_library(TU.INIT_MODELS["e2e_mask_long"], [pair], "e2e_mask_long", 60, str(tmp_path / "lib"), 0, 1)
    index = X.library_index(lib)
    if not index:
        pytest.skip(f"the init model has no trap on {pair}")
    t = index[D.pair_key(pair)]
    _check_hand_over(D.cached_train_storey(*pair), t, "e2e_mask_mem", [t["lo"] + 27, t["hi"]])


# ------------------------------------------------------------------------------------------------ learning
def test_no_replayed_step_reaches_the_rollout_and_the_cap_bootstraps(monkeypatch, tmp_path):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    lib = _hand_library(monkeypatch, tmp_path)
    kw = {"source": D.IsaacStoreys([("ta", 3)], 0), **P.E2E_ENV["e2e_mask_mem"]}
    venv = TU.make_vec("e2e_isaac_ft", 1, "dummy", kw, {"revisit_penalty": -0.03}, dict(TRAPS, share=1.0 - 1e-12))
    env = venv.unwrapped.envs[0]
    assert type(env) is X.TrapNavEnv
    venv.env_method("set_traps", X.library_index(lib))
    starts, seen = [], []
    inner = env.reset

    def reset(**k):
        obs, info = inner(**k)
        starts.append((info["trap_start"], obs, env._phi))
        return obs, info
    env.reset = reset

    class Watch(BaseCallback):
        def _on_step(self):
            seen.append(self.locals["infos"][0])
            return True
    pol = D.PROTOCOL["e2e_isaac_ft"]
    model = PPO(pol["policy"], venv, seed=0, device="cpu", policy_kwargs=pol["policy_kwargs"], n_steps=256,
                batch_size=64, n_epochs=1, gamma=0.995)
    model.learn(256, callback=Watch())
    buf = model.rollout_buffer
    ends = [i for i, x in enumerate(seen) if "trap" in x]
    assert len(seen) == 256 and ends[0] == 99 and seen[99]["trap"]["end"] == X.CAP and seen[99]["episode"]["l"] == 100
    assert seen[99]["TimeLimit.truncated"] is True and seen[99]["metrics"]["end_reason"] == X.CAP
    assert starts[0][0] >= lib["flights"][0]["trap_step"] - X.BEFORE
    _equal({k: buf.observations[k][0] for k in ("map", "vec")}, starts[0][1])     # flattened by the PPO update
    _equal(buf.observations["vec"][100], starts[1][1]["vec"])
    # rewards of the buffer = a real flight's rewards from the hand-over on, the capped step plus gamma x V(last state)
    rec = D.cached_train_storey("ta", 3)

    class Source:
        used = 0

        def __call__(self, rng):
            return rec
    real = TU.RevisitNavEnv(Source(), revisit_penalty=-0.03, **P.E2E_ENV["e2e_mask_mem"])
    real.reset(seed=0)
    h = starts[0][0]
    for a in X.library_index(lib)["ta_s3"]["actions"][:h]:
        real.step(a)
    assert real._phi == starts[0][2] and real._phi < 0.0
    want = [real.step(int(a))[1] for a in buf.actions[:100, 0]]
    assert np.array_equal(buf.rewards[:99, 0], np.array(want[:99], np.float32))
    with torch.no_grad():
        fresh = PPO(pol["policy"], venv, seed=0, device="cpu", policy_kwargs=pol["policy_kwargs"], n_steps=256)
        v = fresh.policy.predict_values(fresh.policy.obs_to_tensor(seen[99]["terminal_observation"])[0]).item()
    assert buf.rewards[99, 0] == pytest.approx(want[99] + 0.995 * v, abs=1e-5) and abs(v) > 1e-6


def test_the_budget_end_applies_before_the_cap(monkeypatch, tmp_path):
    lib = _hand_library(monkeypatch, tmp_path)
    t = X.library_index(lib)["ta_s3"]
    env = X.TrapNavEnv(D.IsaacStoreys([("ta", 3)], 0), share=1.0 - 1e-12, learn_steps=2000, **P.E2E_ENV["e2e_mask_mem"])
    env.set_traps({"ta_s3": dict(t, lo=t["hi"])})
    _obs, info = env.reset(seed=1)
    n = 0
    while True:
        _obs, _r, term, trunc, info = env.step(2 if n % 2 else 6)
        n += 1
        if term or trunc:
            break
    assert n == env.ep.budget - t["hi"] and trunc and not term and info["trap"]["end"] == "budget"
    assert info["trap"]["learn_steps"] == n and info["trap"]["first_views_after_start"] == 0
    assert info["trap"]["first_views_beyond_flight"] == 0


def test_following_the_stored_flight_is_not_counted_as_leaving_the_trap(monkeypatch, tmp_path):
    t = X.library_index(_hand_library(monkeypatch, tmp_path))["ta_s3"]
    ends = []
    for leave in (False, True):
        env = X.TrapNavEnv(D.IsaacStoreys([("ta", 3)], 0), share=1.0 - 1e-12, learn_steps=600,
                           **P.E2E_ENV["e2e_mask_mem"])
        env.set_traps({"ta_s3": dict(t, lo=2, hi=2)})
        _obs, info = env.reset(seed=1)
        assert info["trap_start"] == 2
        a, rng = 0, np.random.default_rng(0)
        for i in range(600):
            if leave and i >= 100:                      # a walk that keeps its heading until it is blocked
                free = E.heading_flags(env.ep) > 0.5
                a = a if free[a] else int(rng.choice(np.flatnonzero(free)))
            else:
                a = t["actions"][2 + i] if 2 + i < len(t["actions"]) else t["actions"][-2 + (i % 2)]
            _obs, _r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        ends.append((info["trap"], env._views()[0]))
    (stay, n_stay), (left, n_left) = ends
    assert stay["first_views_after_start"] > 0 and n_stay == t["columns_viewed"]
    assert stay["first_views_beyond_flight"] == 0
    assert n_left > t["columns_viewed"] and left["first_views_beyond_flight"] == n_left - t["columns_viewed"]
    assert left["first_views_after_start"] > left["first_views_beyond_flight"]


def test_the_training_statistics_keep_trap_episodes_apart():
    def info(r, n, viewed, start):
        return {"episode": {"r": r, "l": n}, "trap": {"start": start},
                "metrics": {"columns_viewed": viewed, "columns_total": 10, "refused": n // 100, "end_reason": "budget"}}
    logs = [X.make_train_log(False), T._make_callback(False)]
    normal = [info(180.0, 2000, 9, None), info(140.0, 1000, 10, None)]
    for cb, extra in zip(logs, ([info(30.0, 600, 2, 0), info(34.0, 300, 4, 512)], [])):
        for t, infos in ((100, [{}, normal[0]]), (200, extra[:1] + normal[1:]), (300, extra[1:] + [{}])):
            cb.num_timesteps, cb.locals = t, {"infos": infos}
            assert cb._on_step() is True
        cb._on_rollout_end()
        cb.locals = {"infos": extra[:1]}
        cb._on_step()
        cb._on_rollout_end()
    trap, plain = logs
    for a, b in zip(trap.updates, plain.updates):                    # the means of a run without the trap episodes
        assert {k: a[k] for k in b if k != "wall_s"} == {k: v for k, v in b.items() if k != "wall_s"}
    first, second = trap.updates
    assert first["episodes"] == 2 and first["viewed_share"] == pytest.approx(0.95) and first["r_mean"] == 160.0
    assert (first["trap_episodes"], first["trap_r_mean"], first["trap_l_mean"]) == (2, 32.0, 450.0)
    assert first["trap_viewed_share"] == pytest.approx(0.3)
    assert second["episodes"] == 0 and second["r_mean"] is None and second["trap_episodes"] == 1
    assert trap.curve["trap"] == [0, 1, 0, 1, 1] and all(len(v) == 5 for v in trap.curve.values())
    assert "trap" not in plain.curve and "trap_episodes" not in plain.updates[0]


def test_share_is_the_probability_on_storeys_with_a_trap(monkeypatch, tmp_path):
    lib = _hand_library(monkeypatch, tmp_path)
    index = {k: v for k, v in X.library_index(lib).items() if k == "ta_s3"}        # tb_s4 without a trap
    src = D.IsaacStoreys(H.FAKE_SPLIT["train"], 0)
    env = X.TrapNavEnv(src, share=0.4, learn_steps=100, **P.E2E_ENV["e2e_mask_long"])
    env.set_traps(index)
    n = collections.Counter()
    starts = []
    for i in range(400):
        _obs, info = env.reset(seed=5 if i == 0 else None)
        n[(info["key"], "trap_start" in info)] += 1
        starts += [info["trap_start"]] if "trap_start" in info else []
    a, b = n[("ta_s3", True)], n[("ta_s3", False)]
    assert n[("tb_s4", True)] == 0 and n[("tb_s4", False)] > 150 and a + b > 150
    assert abs(a / (a + b) - 0.4) < 3.5 * (0.24 / (a + b)) ** 0.5
    t = index["ta_s3"]
    assert min(starts) >= t["lo"] and max(starts) <= t["hi"] and len(set(starts)) > 50


# ------------------------------------------------------------------------------------------------ config and attempt
def test_traps_config_is_checked_and_off_by_default():
    assert TU.validate_config(H._cfg())["traps"] is None
    assert TU.validate_config(H._cfg(traps={"share": 0.4}))["traps"] == {"share": 0.4, "in_steps": 200,
                                                                          "learn_steps": 600, "refresh": 0}
    assert TU.validate_config(H._cfg(traps={"share": 0}))["traps"]["share"] == 0.0
    for bad, text in (({"share": 1.0}, "traps.share"), ({"share": -0.1}, "traps.share"), ({}, "missing key traps.sha"),
                      ({"share": 0.4, "in_steps": 401}, "traps.in_steps"), ({"share": 0.4, "x": 1}, "key traps.x"),
                      ({"share": 0.4, "learn_steps": 99}, "traps.learn_steps"),
                      ({"share": 0.4, "learn_steps": 2001}, "traps.learn_steps"),
                      ({"share": 0.4, "refresh": -1}, "traps.refresh"), ({"share": 0.4, "refresh": 64}, "rollout"),
                      ([], "traps must be an object")):
        with pytest.raises(ValueError, match=text):
            TU.validate_config(H._cfg(traps=bad))


def test_the_a4_config_is_valid_for_an_init_of_either_profile():
    with open(os.path.join(NEXT, "configs", "a4_traps.json"), "rb") as fh:
        data = fh.read()
    assert b"\r" not in data and max(map(len, data.decode("utf-8").splitlines())) <= 120
    raw = json.loads(data)
    with pytest.raises(ValueError, match="placeholder"):
        TU.validate_config(raw)
    raw["init"] = "e2e_mask_long"
    cfg = TU.validate_config(raw)
    assert cfg["traps"] == {"share": 0.4, "in_steps": 200, "learn_steps": 600, "refresh": 1_000_000}
    assert cfg["obs"] == "e2e_mask_mem" and cfg["init_expansion"]["from_obs"] == "e2e_mask_long"
    assert cfg["revisit"] == {"revisit_penalty": -0.03, "revisit_cell_m": 0.25} and cfg["n_envs"] == 16
    assert (cfg["total_steps"], cfg["actor_warmup"], cfg["checkpoint_every"], cfg["seed"]) == (4_000_000, 50_000,
                                                                                              500_000, 0)


def test_a_small_attempt_with_traps_refreshes_records_and_feeds_the_next_one(monkeypatch, tmp_path):
    lines = H._fake_data(monkeypatch, tmp_path)
    monkeypatch.setattr(E, "oracle_steps", lambda st: 200)
    root = str(tmp_path / "root")
    raw = H._cfg(id="tr1", obs="e2e_mask_mem", total_steps=768, checkpoint_every=384, actor_warmup=128,
                 env={"revisit_penalty": -0.03},
                 traps={"share": 0.5, "in_steps": 60, "learn_steps": 100, "refresh": 256})
    log = TU.run_attempt(raw, root=root, device="cpu", vec="dummy", progress=False, trap_workers=1)
    tr = log["traps"]
    assert log["env"]["class"] == "TrapNavEnv" and tr["settings"]["share"] == 0.5
    assert [x["steps"] for x in tr["libraries"]] == [0, 256, 512]
    out = os.path.join(root, "tr1", "traps")
    assert {"traps_0.json", "traps_256.json", "policy_0.zip", "policy_512.zip"} <= set(os.listdir(out))
    doc = json.load(open(os.path.join(out, "traps_0.json"), encoding="utf-8"))
    assert {r["key"] for r in doc["flights"]} == {"ta_s3", "tb_s4"} and doc["obs"] == "e2e_mask_mem"
    assert tr["steps"] == log["steps"] and 0 <= tr["trap_steps"] <= log["steps"]
    assert tr["trap_episodes"] == len(tr["episodes"]["t"]) and sum(tr["episodes"]["l"]) <= tr["trap_steps"]
    assert all(x["n_storey_draws"] == 2 and "coverage_at_cut" in x and "coverage" not in x for x in tr["libraries"])
    assert "lower bound" in tr["coverage_term"] and "other_viewed_share" in tr
    # the curve flags the trap episodes, and the updates count both kinds
    flags = log["curve"]["trap"]
    assert len(flags) == len(log["curve"]["t"]) and sum(flags) == tr["trap_episodes"]
    assert sum(u["trap_episodes"] for u in log["updates"]) == sum(flags)
    assert sum(u["episodes"] for u in log["updates"]) == len(flags) - sum(flags)
    # every record says where training episodes and validation flights start
    starts = ("start up to 60 steps before or up to 60 steps inside a trap of the policy's own deterministic flight; "
              "validation and test flights always start at the storey's start")
    real = (f"3 libraries (storey-draws with a trap: {', '.join(str(x['n_traps']) for x in tr['libraries'])} of 2), "
            f"{tr['trap_episodes']} trap episodes, {100 * tr['trap_step_share']:.0f} % of the training steps")
    assert starts in tr["term"] and starts in lines[0] and real in lines[0]
    assert "share 0.5 of the episodes on storey-draws with a trap" in lines[0]
    TU.validate_attempt("tr1", workers=1, root=root, limit=1, progress=False)
    row = TU.read_record(root)[0]
    assert row["notes"].startswith("trap-state resets") and starts in row["notes"] and real in row["notes"]
    assert f"- tr1: {row['notes']}." in open(os.path.join(root, "record.md"), encoding="utf-8").read().splitlines()
    nxt = dict(raw, id="tr2", init=os.path.join(root, "tr1", "final.zip"), traps=dict(raw["traps"], refresh=0))
    log2 = TU.run_attempt(nxt, root=root, device="cpu", vec="dummy", progress=False, trap_workers=1)
    assert log2["config"]["init_expansion"] is None and len(log2["traps"]["libraries"]) == 1


def test_a_failed_refresh_keeps_the_library_in_use(monkeypatch, tmp_path):
    H._fake_data(monkeypatch, tmp_path)
    monkeypatch.setattr(E, "oracle_steps", lambda st: 200)
    build, calls = X.build_library, []

    def broken(*a, **k):
        calls.append(a)
        if len(calls) > 1:
            raise RuntimeError("pool died")
        return build(*a, **k)
    monkeypatch.setattr(X, "build_library", broken)
    raw = H._cfg(id="tr3", traps={"share": 0.5, "in_steps": 60, "learn_steps": 100, "refresh": 128})
    log = TU.run_attempt(raw, root=str(tmp_path / "root"), device="cpu", vec="dummy", progress=False, trap_workers=1)
    assert len(log["traps"]["libraries"]) == 1 and "pool died" in log["traps"]["refresh_errors"][0]["error"]


def test_a_failed_attempt_keeps_the_realised_trap_counts(monkeypatch, tmp_path):
    H._fake_data(monkeypatch, tmp_path)
    monkeypatch.setattr(E, "oracle_steps", lambda st: 200)
    make = TU.make_schedule_callback

    def failing(cfg):
        cb = make(cfg)
        step = cb._on_step

        def on_step():
            if cb.num_timesteps >= 600:
                raise RuntimeError("device lost")
            return step()
        cb._on_step = on_step
        return cb
    monkeypatch.setattr(TU, "make_schedule_callback", failing)
    root = str(tmp_path / "root")
    raw = H._cfg(id="tr4", total_steps=768, traps={"share": 0.9, "in_steps": 60, "learn_steps": 100})
    with pytest.raises(RuntimeError, match="device lost"):
        TU.run_attempt(raw, root=root, device="cpu", vec="dummy", progress=False, trap_workers=1)
    doc = json.load(open(os.path.join(root, "tr4", "failed.json"), encoding="utf-8"))
    tr = doc["traps"]
    assert len(tr["libraries"]) == 1 and 500 < tr["steps"] <= 600 and tr["trap_episodes"] == len(tr["episodes"]["t"])
    real = f"{tr['trap_episodes']} trap episodes, {100 * tr['trap_step_share']:.0f} % of the training steps"
    row = TU.read_record(root)[0]
    assert row["model"] == "failed" and real in row["notes"]
    TU.validate_attempt("tr4", workers=1, root=root, limit=1, progress=False)          # its checkpoints
    rows = TU.read_record(root)[1:]
    assert rows and all(real in r["notes"] and r["partial"] for r in rows)
    # a failure without traps is recorded as before
    del raw["traps"]
    with pytest.raises(RuntimeError, match="device lost"):
        TU.run_attempt(dict(raw, id="tr5"), root=root, device="cpu", vec="dummy", progress=False)
    doc = json.load(open(os.path.join(root, "tr5", "failed.json"), encoding="utf-8"))
    assert "traps" not in doc and "notes" not in TU.read_record(root)[-1]


# ------------------------------------------------------------------------------------------------ traps absent
SAME = r"""
import hashlib, json, os, sys
folder, out = sys.argv[1:]
sys.path.insert(0, folder)
import dr_isaac_tune as TU
assert os.path.samefile(os.path.dirname(TU.__file__), folder)
TU._log_line = lambda text: None
TU._below_normal()
import torch
torch.set_num_threads(1)
seen = []
make = TU.make_vec
def spy(*a, **k):
    venv = make(*a, **k)
    seen.append([type(e).__name__ for e in venv.unwrapped.envs])
    step = venv.step_wait
    h = hashlib.sha256()
    def step_wait():
        obs, r, d, info = step()
        for x in (obs["map"], obs["vec"], r, d):
            h.update(x.tobytes())
        return obs, r, d, info
    venv.step_wait = step_wait
    seen.append(h)
    return venv
TU.make_vec = spy
raw = {"id": "same", "base_arm": "e2e_isaac_ft", "init": "e2e_mask_long", "obs": "e2e_mask_mem", "total_steps": 512,
       "seed": 0, "n_envs": 2, "actor_warmup": 0, "ppo": {"n_steps": 128, "batch_size": 64, "n_epochs": 2},
       "env": {"revisit_penalty": -0.03, "revisit_cell_m": 0.25}}
log = TU.run_attempt(raw, root=out, device="cpu", vec="dummy", progress=False)
from stable_baselines3 import PPO
sd = PPO.load(os.path.join(out, "same", "final.zip"), device="cpu").policy.state_dict()
w = hashlib.sha256()
for k in sorted(sd):
    w.update(k.encode() + sd[k].numpy().tobytes())
json.dump({"envs": seen[0], "steps": seen[1].hexdigest(), "weights": w.hexdigest(), "n": log["steps"],
           "class": log["env"]["class"]}, open(os.path.join(out, "out.json"), "x"))
"""


def test_traps_absent_gives_the_transitions_and_weights_of_samedata_next(tmp_path):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE", CUDA_VISIBLE_DEVICES="-1")
    folders = {"next": os.path.join(REPO, "scripts", "samedata_next"), "next2": NEXT}
    jobs = [subprocess.Popen([sys.executable, "-B", "-c", SAME, f, str(tmp_path / k)], cwd=REPO, env=env)
            for k, f in folders.items()]
    assert [j.wait(400) for j in jobs] == [0, 0]
    a, b = (json.loads((tmp_path / k / "out.json").read_bytes()) for k in folders)
    assert a == b and a["n"] == 512 and a["class"] == "RevisitNavEnv" and a["envs"] == ["RevisitNavEnv"] * 2


# ------------------------------------------------------------------------------------------------ strategy 5
NR = "e2e_mask_mem_nr"
WALL = [0] * 20 + [2, 0]       # hand storey: east to the wall at x 6.5 m, north (a move), east again (refused)


def _flight(rec, settings, actions, snap_at=()):
    """A plain NavEnv flight of actions on rec: (poses after every step, start first; {s: freeze(Episode)} after s
    steps for s in snap_at, as trap_flight stores them; the Episode at the end)."""
    env = E.NavEnv(storey=rec.storey, **dict(settings, shaping=0.0))
    env.reset(options={"storey": rec.storey, "episode_kwargs": {"true": rec.true, "scan_fn": rec.scan}})
    poses, snaps = [env.ep.pos.copy()], {}
    for i, a in enumerate(actions):
        if i in snap_at:
            snaps[i] = X.freeze(env.ep)
        env.step(a)
        poses.append(env.ep.pos.copy())
    if len(actions) in snap_at:
        snaps[len(actions)] = X.freeze(env.ep)
    return poses, snaps, env.ep


def _snap_file(tmp_path, rec, poses, snaps, name="flight.snap"):
    import pickle
    path = tmp_path / name
    path.write_bytes(pickle.dumps({"key": rec.key, "poses": np.array(poses), "snaps": snaps}))
    return str(path)


class _One:
    """A storey source that always gives rec."""
    used = 0

    def __init__(self, rec):
        self.rec = rec

    def __call__(self, rng):
        return self.rec


def test_a_snapshot_keeps_the_last_successful_move_and_the_flag_rules(monkeypatch, tmp_path):
    H._fake_data(monkeypatch, tmp_path)
    rec = D.cached_train_storey("ta", 3)
    _poses, _snaps, ep = _flight(rec, P.E2E_ENV[NR], WALL)
    assert ep.refused == 1 and ep.last_parts["refused_step"] and ep.last_move == 2      # the refused east is last
    back = X.thaw(X.freeze(ep), E.Episode(rec.storey, 10, true=rec.true, scan_fn=rec.scan))
    assert (back.last_move, back.flag_fallback, back.no_reverse) == (2, True, 8)          # a window of 8 moves
    assert E.heading_flags(back).tolist() == E.heading_flags(ep).tolist()
    assert E.heading_flags(back)[6] == 0.0 and E.heading_flags(back)[0] == 0.0          # south (the way back), east
    assert E.trail_heading(back.trail) == 2 and E.trail_heading(back.trail[:1]) is None


def test_a_hand_over_after_a_refused_step_restores_the_last_successful_move(monkeypatch, tmp_path):
    """The state at the hand-over is the flight's, also when the step before it was refused (the memory's last
    heading is then the refused one, the no-reversal rule's the last move): from a snapshot at that step, from an
    earlier snapshot and a replay, and from a replay from the start."""
    H._fake_data(monkeypatch, tmp_path)
    rec = D.cached_train_storey("ta", 3)
    actions = WALL + [6, 6, 4, 2, 2, 0, 0, 1, 7]
    poses, snaps, _ep = _flight(rec, P.E2E_ENV[NR], actions, (0, 20, 22))
    trap = {"trap_step": 22, "lo": 22, "hi": 22, "columns_viewed": 0, "actions": actions,
            "snapshots": _snap_file(tmp_path, rec, poses, snaps)}
    _check_hand_over(rec, trap, NR, [21, 22, 23], n_next=20)


def test_a_hand_over_refuses_a_snapshot_of_other_flag_rules_or_without_the_last_move(monkeypatch, tmp_path):
    H._fake_data(monkeypatch, tmp_path)
    rec = D.cached_train_storey("ta", 3)
    poses, snaps, _ep = _flight(rec, P.E2E_ENV["e2e_mask_mem"], WALL, (22,))
    t = {"trap_step": 22, "lo": 22, "hi": 22, "columns_viewed": 0, "actions": WALL,
         "snapshots": _snap_file(tmp_path, rec, poses, snaps)}
    env = X.TrapNavEnv(_One(rec), share=1.0 - 1e-12, learn_steps=100, **P.E2E_ENV[NR])
    env.set_traps({rec.key: t})
    with pytest.raises(RuntimeError, match="flag rules"):
        env.reset(seed=0)
    # an Episode pickled before strategy 5 has no last move: the class default (None) disagrees with its trail
    _poses, _snaps, ep = _flight(rec, P.E2E_ENV[NR], WALL)
    del ep.__dict__["last_move"]
    env.set_traps({rec.key: dict(t, snapshots=_snap_file(tmp_path, rec, poses, {22: X.freeze(ep)}, "old.snap"))})
    with pytest.raises(RuntimeError, match="last successful move"):
        env.reset(seed=0)


@pytest.mark.parametrize("name", ["a5_nr", "a5_nr_traps"])
def test_the_configs_of_strategy_5_are_a4_with_the_new_profile(name, tmp_path):
    def read(n):
        with open(os.path.join(NEXT, "configs", n + ".json"), "rb") as fh:
            data = fh.read()
        assert b"\r" not in data and max(map(len, data.decode("utf-8").splitlines())) <= 120
        return json.loads(data)
    raw, a4 = read(name), read("a4_traps")
    same = ("id", "obs", "notes", "traps")
    assert {k: v for k, v in raw.items() if k not in same} == {k: v for k, v in a4.items() if k not in same}
    assert (raw["id"], raw["obs"], raw["init"], raw["total_steps"], raw["checkpoint_every"]) == (
        name, NR, "BEST_SO_FAR", 4_000_000, 500_000)
    assert ("traps" in raw) == name.endswith("_traps") and raw.get("traps", a4["traps"]) == a4["traps"]
    assert raw["notes"] and raw["notes"] != a4["notes"]
    with pytest.raises(ValueError, match="placeholder"):
        TU.validate_config(raw)
    mem = H._mem_zip(tmp_path)
    for init, expanded in ((mem, False), ("e2e_mask_long", True)):          # stand-ins for BEST_SO_FAR
        cfg = TU.validate_config(TU.resolve_init(dict(raw, init=init)))
        assert (cfg["init_expansion"] is not None) == expanded and cfg["obs"] == NR
        assert cfg["env"] == P.E2E_ENV[NR] and cfg["revisit"] == {"revisit_penalty": -0.03, "revisit_cell_m": 0.25}
        assert (cfg["total_steps"], cfg["actor_warmup"], cfg["checkpoint_every"], cfg["seed"], cfg["n_envs"]) == (
            4_000_000, 50_000, 500_000, 0, 16)
        assert cfg["traps"] == (TU.validate_config(dict(a4, init=init))["traps"] if name.endswith("_traps") else None)
