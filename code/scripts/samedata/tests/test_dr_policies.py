"""Tests of dr_policies.py and dr_train.py (plan docs/superpowers/plans/2026-12-20-drone-autonomy.md, Task 3).

CPU only. Training here is a smoke run (2,000 steps per policy on a small hand-built storey); evaluation uses
training seeds (below 1000), never the held-out storeys 1000-1049.
"""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_env as E  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402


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
    """Outline 12 x 8 m, two columns, one wall and a short prop fence (fast smoke-training storey)."""
    props = [W.prop_polygon((6.0, y)) for y in np.arange(0.6, 3.0, 0.4)]
    wall = _rect(2.0, 6.0, 4.0, 6.25)
    return _storey(_rect(0, 0, 12, 8), [_sq(3.5, 3.5, 0.5), _sq(8.5, 4.5, 0.5)], [wall] + props,
                   start=(1.0, 1.0), seed=-2)


def far_column():
    """Outline 20 x 6 m, one column 14 m from the start: no view at the start pose."""
    return _storey(_rect(0, 0, 20, 6), [_sq(15.0, 3.0, 0.5)], start=(1.0, 3.0), seed=-3)


def boxed_storey():
    """Column H00 open; column H01 boxed in by a closed square ring of props (as in test_dr_env)."""
    ring = []
    cx, cy, h = 10.5, 4.0, 0.8
    for v in np.arange(-h, h, 0.1):
        ring += [(cx + v, cy - h), (cx + h, cy + v), (cx - v, cy + h), (cx - h, cy - v)]
    props = [W.prop_polygon(p) for p in ring]
    return _storey(_rect(0, 0, 14, 8), [_sq(3.5, 4.0, 0.5), _sq(10.5, 4.0, 0.5)], props, start=(7.0, 1.0),
                   seed=-4)


def fence_storey():
    """Outline 12 x 6 m, column at (9.5, 3); a prop fence across x = 5 with a gap at the top."""
    props = [W.prop_polygon((5.0, y)) for y in np.arange(0.4, 4.6, 0.12)]
    return _storey(_rect(0, 0, 12, 6), [_sq(9.5, 3.0, 0.5)], props, start=(1.0, 3.0), seed=-5)


def no_props(seed, level="low"):
    """Procedural storey with its props removed (walls, boxes and columns kept)."""
    st = W.make_storey(seed, level)
    nw, npr = st.meta["n_walls"], st.meta["n_props"]
    return W.Storey(outline=st.outline, columns=list(st.columns), column_ids=list(st.column_ids),
                    obstacles=list(st.obstacles[:nw]) + list(st.obstacles[nw + npr:]), start=st.start.copy(),
                    level="noprops", seed=seed)


class Stub:
    """Stands in for a stable-baselines3 model: predict(obs, deterministic) -> (action, None)."""

    def __init__(self, fn):
        self.fn = fn
        self.calls = 0
        self.flags = set()

    def predict(self, obs, deterministic=False):
        self.calls += 1
        self.flags.add(deterministic)
        return np.array(self.fn(obs)), None


def _check_result(res, st):
    for k in E.METRIC_KEYS:
        assert k in res, k
    path = np.asarray(res["path"], float)
    assert path.shape == (res["moves"] + 1, 2)
    assert set(res["views"]) == set(st.column_ids)
    assert sum(len(v) for v in res["views"].values()) == res["views_total"]
    assert res["steps"] == res["moves"] + res["refused"]
    assert math.isclose(res["path_m"], 0.25 * res["moves"])
    true = W.true_grid(st)
    for a, b in zip(path[:-1], path[1:]):
        assert math.isclose(float(np.hypot(*(b - a))), 0.25, abs_tol=1e-9)
        assert E.segment_free(true, a, b)
    for k in P.LOCK_KEYS:                             # fix round: lock fields on every runner's result
        assert k in res, k
    t, rep = res["trailing_refused"], res["repeat_refused"]
    assert 0 <= t <= res["refused"]
    assert 0 <= rep <= max(0, res["refused"] - 1)     # the first refusal of an episode is never a repeat
    assert isinstance(res["stuck"], bool)
    if res["stuck"]:
        assert res["end_reason"] == "budget" and t >= 2


# ------------------------------------------------------------------------------------------------ baselines
def test_greedy_choice_takes_the_first_open_row():
    obs = np.zeros((16, 8), np.float32)
    obs[3:, 7] = 1.0                                  # rows 3.. are padding
    obs[0, 5] = 1.0                                   # row 0 finished
    assert P.greedy_choice(obs) == 1
    obs[1, 5] = obs[2, 5] = 1.0                       # every real row finished: nearest row
    assert P.greedy_choice(obs) == 0
    pad = np.zeros((16, 8), np.float32)
    pad[:, 7] = 1.0
    assert P.greedy_choice(pad) == 0


def test_oracle_and_greedy_reach_every_column_on_a_storey_without_props():
    st = no_props(3)
    true = W.true_grid(st)
    assert all(E.reachable_views(true, st).values())
    budget = E.BUDGET_FACTOR * E.oracle_steps(st)
    for fn in (P.run_oracle, P.run_greedy):
        res = fn(st)
        _check_result(res, st)
        assert res["budget"] == budget
        assert res["columns_viewed"] == res["columns_total"] == len(st.column_ids)
        assert res["unreachable"] == 0 and res["success"]
        assert res["completed"] and res["end_reason"] == "complete"
        assert res["steps"] <= budget
    assert P.run_oracle(st)["refused"] == 0


def test_greedy_never_reports_a_refused_step_as_a_move(monkeypatch):
    st = fence_storey()

    def blind(true, xy, n_beams=W.N_BEAMS, max_range=W.MAX_RANGE):
        return np.full(n_beams, float(max_range))     # the online map never learns the fence
    monkeypatch.setattr(W, "scan", blind)
    res = P.run_greedy(st)
    assert res["refused"] > 0
    _check_result(res, st)
    assert res["done"]
    orc = P.run_oracle(st)                            # the oracle plans on the true map: the blind sensor is no matter
    _check_result(orc, st)
    assert orc["refused"] == 0 and orc["completed"] and orc["columns_viewed"] == 1


def test_greedy_runs_on_greedy_choice(monkeypatch):
    seen = []
    orig = P.greedy_choice
    monkeypatch.setattr(P, "greedy_choice", lambda obs: seen.append(1) or orig(obs))
    res = P.run_greedy(small_storey())
    assert res["decisions"] == len(seen) > 0


def test_oracle_and_greedy_end_when_a_column_is_boxed_in():
    st = boxed_storey()
    for fn in (P.run_oracle, P.run_greedy):
        res = fn(st)
        _check_result(res, st)
        assert res["unreachable"] == 1
        assert res["columns_viewed"] == 1
        assert res["success"] and res["done"]
        assert len(res["views"]["H01"]) == 0


def test_oracle_takes_three_views_per_column_where_possible():
    st = small_storey()
    res = P.run_oracle(st)
    _check_result(res, st)
    assert res["completed"]
    true = W.true_grid(st)
    for cid, poly in zip(st.column_ids, st.columns):
        v = res["views"][cid]
        assert len(v) == 3
        for i in range(len(v)):
            assert W.valid_view(true, v[i], poly, v[:i])


def test_runner_results_carry_path_and_views_in_the_twin_format():
    import dr_twin
    st = small_storey()
    res = P.run_greedy(st)
    _check_result(res, st)
    assert res["policy"] == "greedy"
    views = dr_twin.views_of_result(res, st)
    assert views is not None and len(views) == res["views_total"]
    json.dumps(res, allow_nan=False)                  # plain Python types only


# ------------------------------------------------------------------------------------------------ learned runners
def test_run_hybrid_drives_select_env_with_the_model():
    st = small_storey()
    res = P.run_hybrid(st, Stub(lambda obs: 0))
    env = E.SelectEnv(storey=st)
    obs, _ = env.reset(options={"storey": st})
    while not env.ep.done:
        obs, _r, _te, _tr, _i = env.step(0)
    ref = env.ep.metrics()
    for k, v in ref.items():
        assert res[k] == v, k
    assert res["policy"] == "hybrid" and res["decisions"] > 0 and res["deterministic"]
    _check_result(res, st)
    stub = Stub(lambda obs: 0)
    P.run_hybrid(st, stub)
    assert stub.flags == {True}                       # deterministic actions by default
    P.run_hybrid(st, stub, deterministic=False)
    assert stub.flags == {True, False}


def test_run_e2e_drives_nav_env_with_the_model():
    st = small_storey()

    def toward_nearest(obs):
        dx, dy = obs["vec"][0], obs["vec"][1]
        return int(round(math.degrees(math.atan2(dy, dx)) / 45.0)) % 8
    stub = Stub(toward_nearest)
    res = P.run_e2e(st, stub)
    env = E.NavEnv(storey=st)
    obs, _ = env.reset(options={"storey": st})
    n = 0
    while not env.ep.done:
        obs, _r, _te, _tr, _i = env.step(toward_nearest(obs))
        n += 1
    for k, v in env.ep.metrics().items():
        assert res[k] == v, k
    assert res["decisions"] == n == stub.calls
    assert stub.flags == {True} and res["deterministic"]
    _check_result(res, st)


def _scripted(seq, then):
    """Action i of a run: seq[i] while i < len(seq), then then(i - len(seq)) (fresh counter per call)."""
    def make():
        i = [0]

        def fn(obs):
            k = i[0]
            i[0] += 1
            return seq[k] if k < len(seq) else then(k - len(seq))
        return fn
    return make


def _expected_lock(st, make, budget):
    """Lock fields from a manual NavEnv loop (info['refused'] and the pose before each step), not the runner."""
    env = E.NavEnv(storey=st)
    obs, _ = env.reset(options={"storey": st, "budget": budget})
    fn = make()
    steps = []
    while not env.ep.done:
        a = int(fn(obs))
        pose = (round(float(env.ep.pos[0]), 9), round(float(env.ep.pos[1]), 9))
        obs, _r, _te, _tr, info = env.step(a)
        steps.append((a, bool(info["refused"]), pose))
    tail = []
    for a, ref, _p in reversed(steps):
        if not ref:
            break
        tail.insert(0, a)
    seen, rep = set(), 0
    for a, ref, p in steps:
        if ref:
            rep += int((p, a) in seen)
            seen.add((p, a))
    stuck = env.ep.end_reason == "budget" and len(tail) >= 2 and tail[-1] in tail[:-1]
    return {"trailing_refused": len(tail), "repeat_refused": rep, "stuck": stuck}, env.ep.metrics()


def test_e2e_lock_fields_follow_the_steps():
    """Reviewer finding (fix round): a deterministic NavEnv policy that is refused once sees the same observation
    and is refused to the end; the result says so (trailing_refused, repeat_refused, stuck)."""
    st = far_column()                                 # start (1, 3); heading 4 (west) is refused from x = 0.5
    west = _scripted([], lambda i: 4)
    to_corner = [4, 4] + [6] * 10                     # (0.5, 3) then south to the corner (0.5, 0.5)
    cases = [
        # (actions, budget, moves, refused, trailing, repeat, stuck)
        (west, 12, 2, 10, 10, 9, True),               # deterministic lock: every step after the first refusal
        (west, 3, 2, 1, 1, 0, False),                 # refused only on the last step: no repeat, not stuck
        (_scripted([4] * 5, lambda i: 0), 12, 9, 3, 0, 2, False),          # refused 3 times, then flies east
        (_scripted(to_corner, lambda i: (4, 6)[i % 2]), 18, 12, 6, 6, 4, True),   # cycles two refused headings
        (_scripted(to_corner, lambda i: (4, 6)[i % 2]), 14, 12, 2, 2, 0, False),  # two refusals, no repeat
    ]
    for make, budget, moves, refused, trailing, repeat, stuck in cases:
        stub = Stub(make())
        res = P.run_e2e(st, stub, budget=budget)
        _check_result(res, st)
        assert res["end_reason"] == "budget" and res["steps"] == budget
        assert (res["moves"], res["refused"]) == (moves, refused)
        got = {k: res[k] for k in P.LOCK_KEYS}
        assert got == {"trailing_refused": trailing, "repeat_refused": repeat, "stuck": stuck}
        exp, metrics = _expected_lock(st, make, budget)
        assert got == exp
        for k, v in metrics.items():                  # the step log never changes the episode
            assert res[k] == v, k


def test_lock_fields_are_quiet_on_clean_runs_and_reach_rows_and_summary():
    st = small_storey()
    for res in (P.run_oracle(st), P.run_greedy(st), P.run_hybrid(st, Stub(lambda obs: 0))):
        _check_result(res, st)
        assert res["completed"] and res["refused"] == 0
        assert {k: res[k] for k in P.LOCK_KEYS} == {"trailing_refused": 0, "repeat_refused": 0, "stuck": False}
    for k in P.LOCK_KEYS:
        assert k in T.ROW_KEYS and k in T.SUMMARY_KEYS
    base = {k: 0 for k in E.METRIC_KEYS}
    locked = dict(base, refused=10, steps=12, trailing_refused=10, repeat_refused=9, stuck=True)
    free = dict(base, trailing_refused=0, repeat_refused=0, stuck=False)
    rows = [T.eval_row(locked, "e2e", 0, "low", 5, "f5", 0.0), T.eval_row(free, "e2e", 0, "low", 6, "f6", 0.0)]
    assert rows[0]["stuck"] is True and rows[0]["trailing_refused"] == 10 and rows[0]["repeat_refused"] == 9
    assert rows[1]["stuck"] is False and rows[0]["sample_seed"] is None
    g, = T.summarize(rows)["groups"]
    assert g["mean"]["stuck"] == 0.5 and g["mean"]["trailing_refused"] == 5.0 and g["mean"]["repeat_refused"] == 4.5


def test_zero_view_policy_still_writes_metrics_and_summary():
    st = far_column()
    res = P.run_e2e(st, Stub(lambda obs: E.N_HEADINGS))    # stops at once
    assert res["end_reason"] == "stop"
    assert res["columns_viewed"] == 0 and res["views_per_column"] == 0.0 and res["views_total"] == 0
    assert res["path_m"] == 0.0 and res["steps"] == 0 and not res["success"]
    hyb = P.run_hybrid(boxed_storey(), Stub(lambda obs: 0))
    assert hyb["done"]
    rows = []
    for s in (1, 2):
        for pol, seed, r in (("e2e", 0, res), ("hybrid", 0, res), ("greedy", None, res)):
            rows.append(T.eval_row(r, pol, seed, "low", s, "f%d" % s, 0.0))
    summ = T.summarize(rows)
    json.dumps(summ, allow_nan=False)
    g = [x for x in summ["groups"] if x["policy"] == "e2e"][0]
    assert g["n"] == 2 and g["mean"]["columns_viewed"] == 0.0 and g["mean"]["views_per_column"] == 0.0
    assert g["sd"]["columns_viewed"] == 0.0
    pairs = [p for p in summ["paired"] if p["a"] == "e2e" and p["b"] == "greedy"]
    assert pairs and all(p["mean"] == 0.0 and p["ci95"] == [0.0, 0.0] for p in pairs)
    got = {(p["a"], p["a_seed"], p["b"], p["b_seed"], p["metric"], p["n"]) for p in summ["paired"]}
    assert got == {(a, 0, b, sb, m, 2) for a, b, sb in (("hybrid", "greedy", None), ("e2e", "greedy", None),
                                                         ("hybrid", "e2e", 0)) for m in ("columns_viewed", "path_m")}
    one = T.summarize(rows[:3])                        # n = 1 per group
    json.dumps(one, allow_nan=False)
    assert all(x["sd"]["path_m"] == 0.0 for x in one["groups"])


def test_paired_bootstrap_follows_the_protocol():
    rows = []
    rng = np.random.default_rng(5)
    a = rng.integers(5, 20, 12).astype(float)
    d = rng.normal(1.0, 2.0, 12)
    for i in range(12):
        base = {k: 0 for k in E.METRIC_KEYS}
        g = dict(base, columns_viewed=float(a[i]), path_m=100.0 + i)
        h = dict(base, columns_viewed=float(a[i] + d[i]), path_m=90.0 + i)
        rows.append(T.eval_row(g, "greedy", None, "mid", 1000 + i, "f", 0.0))
        rows.append(T.eval_row(h, "hybrid", 0, "mid", 1000 + i, "f", 0.0))
    s1, s2 = T.summarize(rows), T.summarize(rows)
    assert s1 == s2
    p = [x for x in s1["paired"] if (x["a"], x["b"], x["metric"]) == ("hybrid", "greedy", "columns_viewed")][0]
    boot = np.random.default_rng(0)
    idx = boot.integers(0, 12, size=(2000, 12))
    m = d[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    assert p["n"] == 12 and p["level"] == "mid" and p["a_seed"] == 0 and p["b_seed"] is None
    assert math.isclose(p["mean"], float(d.mean()), abs_tol=1e-12)
    assert np.allclose(p["ci95"], [lo, hi], atol=1e-12)
    q = [x for x in s1["paired"] if (x["a"], x["b"], x["metric"]) == ("hybrid", "greedy", "path_m")][0]
    assert q["mean"] == -10.0 and np.allclose(q["ci95"], [-10.0, -10.0])
    assert T.N_BOOT == 2000 and T.BOOT_SEED == 0


# ------------------------------------------------------------------------------------------------ training
def test_protocol_values():
    assert T.PROTOCOL["e2e"]["steps"] == 2_000_000 and T.PROTOCOL["e2e"]["n_envs"] == 8
    assert T.PROTOCOL["e2e"]["policy"] == "MultiInputPolicy"
    assert T.PROTOCOL["hybrid"]["steps"] == 20_000  # addendum C change 2
    assert True and T.PROTOCOL["hybrid"]["policy"] == "MlpPolicy"
    assert T.PPO_KW == {"n_steps": 1024, "batch_size": 256}
    assert T.TRAIN_SEEDS == (0,)                       # addendum C change 1
    assert list(T.EVAL_STOREYS) == list(range(1000, 1050))
    assert T.TRAIN_SEED_RANGE == (0, 1000)
    assert T.parse_ints("1000-1003") == [1000, 1001, 1002, 1003]
    assert T.parse_ints("5,7") == [5, 7]


def test_repeat_storeys_keeps_a_draw_for_its_step_quota_and_pickles():
    import pickle
    fn = T.RepeatStoreys(("low",), (3, 5), reuse_steps=10)
    rng = np.random.default_rng(0)
    a = fn(rng)
    assert a.level == "low" and 3 <= a.seed < 5
    fn.used = 9
    assert fn(rng) is a                               # fewer than 10 steps flown on it: kept
    fn.used = 10
    c = fn(rng)
    assert c is not a and fn.used == 0
    fresh = T.RepeatStoreys(("low",), (3, 5), reuse_steps=0)
    assert fresh(rng) is not fresh(rng)               # quota 0: a new storey every episode
    fn2 = pickle.loads(pickle.dumps(T.RepeatStoreys(("low", "mid"), (0, 1000), reuse_steps=500)))
    assert fn2.reuse_steps == 500 and fn2.levels == ("low", "mid")
    env = T.make_env("e2e")                           # protocol storey_fn counts the steps flown
    env.reset(seed=0)
    for _ in range(3):
        env.step(0)
    assert env.storey_fn_ref.used == 3 and env.storey_fn_ref.reuse_steps == T.E2E_REUSE_STEPS
    assert T.PROTOCOL["e2e"]["reuse_steps"] == 500 and T.PROTOCOL["hybrid"]["reuse_steps"] == 0


@pytest.fixture(scope="module")
def smoke_models(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("models"))
    logs = {}
    for pol, vec in (("hybrid", "subproc"), ("e2e", "dummy")):
        logs[pol] = T.train(pol, 0, out_dir=d, total_steps=2000, n_envs=2, vec=vec,
                            env_kwargs={"storey": small_storey()}, progress=False)
    return d, logs


def test_smoke_train_runs_and_saves(smoke_models):
    from stable_baselines3 import PPO
    d, logs = smoke_models
    for pol in ("hybrid", "e2e"):
        mp = os.path.join(d, f"{pol}_seed0.zip")
        lp = os.path.join(d, f"{pol}_seed0_train.json")
        assert os.path.exists(mp) and os.path.exists(lp)
        raw = open(lp, "rb").read()
        assert b"\r\n" not in raw
        log = json.loads(raw)
        assert log == json.loads(json.dumps(logs[pol]))
        assert log["policy"] == pol and log["seed"] == 0
        assert log["steps"] >= 2000 and log["wall_s"] > 0
        assert log["ppo"]["n_steps"] == 1024 and log["ppo"]["batch_size"] == 256
        assert log["policy_class"] == T.PROTOCOL[pol]["policy"]
        assert len(log["curve"]["t"]) == len(log["curve"]["r"]) == len(log["curve"]["l"]) > 0
        assert log["updates"] and log["updates"][-1]["t"] == log["steps"]
        assert log["model_sha16"] == T.sha16(mp)
        model = PPO.load(mp, device="cpu")
        env = E.SelectEnv(storey=small_storey()) if pol == "hybrid" else E.NavEnv(storey=small_storey())
        obs, _ = env.reset(options={"storey": small_storey()})
        a, _ = model.predict(obs, deterministic=True)
        assert env.action_space.contains(int(a))


def test_train_refuses_existing_outputs(smoke_models):
    d, _ = smoke_models
    with pytest.raises(FileExistsError):
        T.train("hybrid", 0, out_dir=d, total_steps=2000, n_envs=1, vec="dummy",
                env_kwargs={"storey": small_storey()}, progress=False)


def test_cli_train_maps_arguments_and_guards_the_models_folder(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(T, "train", lambda *a, **kw: calls.append((a, kw)) or {"steps": 0, "wall_s": 0.0,
                                                                                "updates": []})
    with pytest.raises(SystemExit):
        T.main(["train", "--policy", "e2e", "--seed", "0", "--steps", "2000"])
    with pytest.raises(SystemExit):
        T.main(["train", "--policy", "e2e", "--seed", "0", "--n-envs", "4"])
    assert calls == []
    T.main(["train", "--policy", "e2e", "--seed", "0", "--steps", "2000", "--n-envs", "2", "--vec", "dummy",
            "--out-dir", str(tmp_path)])
    (a, kw), = calls
    assert a == ("e2e", 0) and kw["out_dir"] == str(tmp_path) and kw["total_steps"] == 2000
    assert kw["n_envs"] == 2 and kw["vec"] == "dummy"
    calls.clear()
    T.main(["train", "--policy", "hybrid", "--seed", "0", "--out-dir", str(tmp_path)])
    (a, kw), = calls
    assert kw["total_steps"] is None and kw["n_envs"] is None


def test_subprocess_vector_env_runs():
    venv = T.make_vec("hybrid", 2, vec="subproc", env_kwargs={"storey": small_storey()})
    try:
        obs = venv.reset()
        assert obs.shape == (2, E.N_CAND, E.CAND_FEATS)
        for _ in range(3):
            obs, rew, done, infos = venv.step(np.zeros(2, np.int64))
            assert obs.shape == (2, E.N_CAND, E.CAND_FEATS) and rew.shape == (2,)
    finally:
        venv.close()


# ------------------------------------------------------------------------------------------------ evaluation
def test_evaluate_is_the_same_with_one_or_two_workers():
    storeys = [small_storey(), boxed_storey()]
    r1 = T.evaluate(["oracle", "greedy"], storeys, seeds=(), workers=1)
    r2 = T.evaluate(["oracle", "greedy"], storeys, seeds=(), workers=2)
    assert len(r1) == len(r2) == 4
    strip = [{k: v for k, v in r.items() if k != "seconds"} for r in r1]
    assert strip == [{k: v for k, v in r.items() if k != "seconds"} for r in r2]
    assert [(r["policy"], r["storey_seed"]) for r in r1] == [("oracle", -2), ("greedy", -2), ("oracle", -4),
                                                             ("greedy", -4)]


def test_stochastic_eval_is_reproducible(smoke_models):
    """Fix round: the --stochastic arm (the alternative to deterministic actions) seeds torch per learned episode
    from (policy, seed, level, storey seed), so runs and workers give the same rows."""
    d, _ = smoke_models
    storeys = [small_storey(), fence_storey()]
    r1 = T.evaluate(["e2e", "greedy"], storeys, seeds=(0,), models_dir=d, workers=1, deterministic=False)
    r2 = T.evaluate(["e2e", "greedy"], storeys, seeds=(0,), models_dir=d, workers=2, deterministic=False)
    strip = [{k: v for k, v in r.items() if k != "seconds"} for r in r1]
    assert strip == [{k: v for k, v in r.items() if k != "seconds"} for r in r2]
    for r in r1:
        if r["policy"] == "e2e":
            assert r["sample_seed"] == T.sample_seed("e2e", 0, r["level"], r["storey_seed"])
        else:
            assert r["sample_seed"] is None           # oracle and greedy never sample
    assert T.sample_seed("e2e", 0, "low", 5) != T.sample_seed("e2e", 0, "low", 6)
    assert T.sample_seed("e2e", 0, "low", 5) != T.sample_seed("hybrid", 0, "low", 5)
    assert 0 <= T.sample_seed("e2e", 0, "low", 5) < 2 ** 32
    det = T.evaluate(["e2e"], storeys[:1], seeds=(0,), models_dir=d, workers=1, deterministic=True)
    assert det[0]["sample_seed"] is None


def test_eval_refuses_a_missing_model(tmp_path):
    with pytest.raises(SystemExit):
        T.main(["eval", "--out", "x", "--storeys", "5", "--levels", "low", "--policies", "hybrid",
                "--models", str(tmp_path), "--out-dir", str(tmp_path)])
    assert not os.path.exists(os.path.join(str(tmp_path), "x.json"))


def test_eval_on_two_storeys_writes_the_json_once_with_every_metric_key(smoke_models, tmp_path):
    d, _ = smoke_models
    args = ["eval", "--out", "smoke", "--storeys", "5-6", "--levels", "low", "--seeds", "0", "--models", d,
            "--out-dir", str(tmp_path), "--workers", "2"]
    T.main(args)
    p = os.path.join(str(tmp_path), "smoke.json")
    raw = open(p, "rb").read()
    assert b"\r\n" not in raw
    doc = json.loads(raw)
    rows = doc["rows"]
    assert len(rows) == 2 * 4
    assert {r["policy"] for r in rows} == {"oracle", "greedy", "hybrid", "e2e"}
    assert {r["storey_seed"] for r in rows} == {5, 6} and {r["level"] for r in rows} == {"low"}
    for r in rows:
        for k in E.METRIC_KEYS + ("policy", "seed", "level", "storey_seed", "fingerprint", "budget", "end_reason"):
            assert k in r, k
        assert (r["seed"] is None) == (r["policy"] in ("oracle", "greedy"))
        for k in P.LOCK_KEYS:                         # fix round: a lock shows in every row
            assert r[k] is not None, k
        assert r["sample_seed"] is None               # deterministic actions
    fp = {}
    for r in rows:
        fp.setdefault(r["storey_seed"], set()).add(r["fingerprint"])
    assert all(len(v) == 1 for v in fp.values())
    assert doc["metric_keys"] == list(E.METRIC_KEYS)
    assert all(k in doc["row_keys"] for k in P.LOCK_KEYS)
    assert set(doc["models"]) == {"hybrid_seed0", "e2e_seed0"}
    assert doc["summary"]["groups"] and doc["summary"]["paired"]
    with pytest.raises(SystemExit):
        T.main(args)
    assert open(p, "rb").read() == raw

# ---------------------------------------------------------------- addendum C change 3 (21 Dec 2026): shaped e2e
def test_e2e_shaped_is_a_learned_policy_with_its_env_settings():
    assert "e2e_shaped" in P.POLICIES and "e2e_shaped" in P.LEARNED
    assert P.E2E_ENV["e2e"] == {}
    assert P.E2E_ENV["e2e_shaped"] == {"shaping": 0.1, "heading_flags": True}


class _StopModel:
    """Fake model: checks the observation size, then stops."""

    def __init__(self, dim):
        self.dim = dim
        self.seen = 0

    def predict(self, obs, deterministic=True):
        assert obs["vec"].shape == (self.dim,)
        self.seen += 1
        return np.array([E.N_HEADINGS]), None


def test_run_policy_gives_e2e_shaped_its_heading_flags():
    st = _storey(_rect(0, 0, 14, 6), [_sq(10.0, 3.0, 0.5)], start=(3.0, 3.0))
    m = _StopModel(E.VEC_DIM + E.N_HEADINGS)
    res = P.run_policy("e2e_shaped", st, model=m)
    assert m.seen == 1 and res["policy"] == "e2e_shaped" and res["end_reason"] == "stop"


def test_train_protocol_has_the_shaped_e2e_arm():
    cfg = T.PROTOCOL["e2e_shaped"]
    assert cfg["env"] == "NavEnv" and cfg["policy"] == "MultiInputPolicy"
    assert cfg["steps"] == 3_000_000 and cfg["n_envs"] == 10
    assert cfg["ppo"] == {"ent_coef": 0.01}
    env = T.make_env("e2e_shaped")
    assert env.shaping == 0.1 and env.heading_flags is True


def test_train_protocol_has_the_masked_e2e_arm():
    import dr_nets as N
    cfg = T.PROTOCOL["e2e_mask"]
    assert cfg["policy"] is N.MaskedMultiInputPolicy and cfg["env"] == "NavEnv"
    assert cfg["steps"] == 4_000_000 and cfg["n_envs"] == 8
    assert cfg["ppo"] == {"gamma": 0.995, "gae_lambda": 0.95, "ent_coef": 0.01, "n_epochs": 4, "n_steps": 512,
                          "batch_size": 1024}
    assert cfg["policy_kwargs"] is N.POLICY_KWARGS
    assert P.E2E_ENV["e2e_mask"] == dict(shaping=0.1, heading_flags=True, stop_action=False, refused_penalty=-0.05,
                                         shaping_count_m=8.0, shaping_gamma=0.995, shaping_on_end=True,
                                         extra_channels=True, time_feature=True)
    assert "e2e_mask" in P.LEARNED and "e2e_mask" in P.POLICIES
    env = T.make_env("e2e_mask")
    assert env.action_space.n == E.N_HEADINGS and env.observation_space["map"].shape[0] == 5


def test_train_saves_checkpoints_without_overwriting(tmp_path):
    """21 Dec 2026: long arms save a checkpoint every checkpoint_every steps (for held-out checks during training)."""
    st = _storey(_rect(0, 0, 14, 6), [_sq(10.0, 3.0, 0.5)], start=(3.0, 3.0))
    T.train("e2e_mask", 0, out_dir=str(tmp_path), total_steps=1024, n_envs=1, vec="dummy",
            env_kwargs={"storey": st}, progress=False, checkpoint_every=512)
    ck = sorted(os.listdir(os.path.join(str(tmp_path), "checkpoints")))
    assert ck == ["e2e_mask_seed0_512_steps.zip", "e2e_mask_seed0_1024_steps.zip"] or ck == [
        "e2e_mask_seed0_1024_steps.zip", "e2e_mask_seed0_512_steps.zip"]


# ---------------------------------------------------------------- change 3e (21 Dec 2026): e2e_mask continued
def test_repeat_storeys_level_weights_pick_levels_by_weight():
    rng = np.random.default_rng(0)
    only_high = T.RepeatStoreys(W.LEVELS, (0, 1000), 0, level_weights=(0.0, 0.0, 1.0))
    assert {only_high(rng).level for _ in range(6)} == {"high"}
    assert only_high.describe()["level_weights"] == [0.0, 0.0, 1.0]


def test_repeat_storeys_without_weights_draws_as_before():
    a, b = T.RepeatStoreys(W.LEVELS, (0, 1000), 0), T.RepeatStoreys(W.LEVELS, (0, 1000), 0, level_weights=None)
    ra, rb = np.random.default_rng(3), np.random.default_rng(3)
    assert [(s.seed, s.level) for s in (a(ra) for _ in range(5))] == [(s.seed, s.level) for s in (b(rb) for _ in
                                                                                                  range(5))]


def test_train_protocol_has_the_continued_masked_arm():
    cfg, base = T.PROTOCOL["e2e_mask_long"], T.PROTOCOL["e2e_mask"]
    assert cfg["init"] == "e2e_mask" and cfg["actor_warmup"] == 0
    assert cfg["steps"] == 4_000_000 and cfg["n_envs"] == 16
    assert cfg["level_weights"] == (0.2, 0.3, 0.5)
    assert cfg["ppo"] == base["ppo"] and cfg["policy"] is base["policy"]
    assert cfg["policy_kwargs"] is base["policy_kwargs"]
    assert P.E2E_ENV["e2e_mask_long"] == P.E2E_ENV["e2e_mask"] and "e2e_mask_long" in P.LEARNED
    env = T.make_env("e2e_mask_long")
    assert env.storey_fn_ref.level_weights == (0.2, 0.3, 0.5)


def test_train_protocol_has_the_multiscale_masked_arm():
    cfg, base = T.PROTOCOL["e2e_mask_ms"], T.PROTOCOL["e2e_mask"]
    assert "init" not in cfg and cfg["steps"] == 5_000_000 and cfg["n_envs"] == 16
    assert cfg["level_weights"] == (0.2, 0.3, 0.5) and cfg["ppo"] == base["ppo"] and cfg["policy"] is base["policy"]
    assert P.E2E_ENV["e2e_mask_ms"] == dict(P.E2E_ENV["e2e_mask"], fine_channels=True)
    assert "e2e_mask_ms" in P.LEARNED
    env = T.make_env("e2e_mask_ms")
    assert env.observation_space["map"].shape == (8, E.MAP_CELLS, E.MAP_CELLS)
