"""Tests of dr_isaac_train.py (brief .superpowers/sdd/2026-12-21-drone-isaac-train/brief.md; protocol addendum C
change 5): the split with the 40 test storey-draws held out, the flight-plane cross-section sensor equal to
dr_isaac.mesh_scan within 1e-9 m at poses off the lines of drawn faces, the Isaac training environment with
e2e_mask_long's spaces, training and validation runs.

The split and sensor tests read the base scene package and the base dataset gercekci-v2 through dr_isaac (frame_ref
only) and load training-pool storey-draws only, never one of the 40 test storey-draws. The environment, training and
evaluation tests fly hand-built planar storeys through a fake storey loader and write only under tmp_path.
"""
import collections
import dataclasses
import functools
import hashlib
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_env as E  # noqa: E402
import dr_isaac as I  # noqa: E402
import dr_isaac_train as IT  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402


# ------------------------------------------------------------------------------------------------ helpers
@functools.lru_cache(maxsize=1)
def _split():
    return IT.split()


@functools.lru_cache(maxsize=4)
def _isaac(draw, storey):
    """A training-pool storey-draw as an IsaacStorey (with meshes, for mesh_scan); refuses a held-out one."""
    assert (draw, storey) not in set(_split()["test"])
    return I.load_storey(draw, storey)


def _pool_picks():
    """The first training storey-draw of each storey (3, 4 and 5) in the split's training order."""
    out = {}
    for d, st in _split()["train"]:
        out.setdefault(st, (d, st))
    return [out[k] for k in sorted(out)]


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _hand_storey(seed=-1, shift=0.0):
    """Outline 12 x 8 m, two 0.5 m columns, one wall; start (1, 1)."""
    cols = [_rect(4.75 + shift, 3.75, 5.25 + shift, 4.25), _rect(8.75, 5.75, 9.25, 6.25)]
    return W.Storey(outline=_rect(0, 0, 12, 8), columns=cols, column_ids=["H00", "H01"],
                    obstacles=[_rect(6.5, 0.0, 6.75, 2.5)], start=np.array([1.0, 1.0]), level="hand", seed=seed)


@dataclasses.dataclass(eq=False)
class _PlanarRecord(IT.TrainStorey):
    """A TrainStorey whose sensor is the planar grid scan (no Isaac section)."""

    def scan(self, xy):
        return W.scan(self.true, xy)


def _fake_loader(calls):
    """loader(draw, storey) -> a hand-built planar record (the column of storey 'b' sits 1 m further right)."""
    def load(draw, storey):
        calls.append((draw, storey))
        st = _hand_storey(seed=int(storey), shift=1.0 if draw.endswith("b") else 0.0)
        return _PlanarRecord(key=f"{draw}_s{storey}", draw=draw, storey_index=int(storey), floor_top=0.0, storey=st,
                             true=W.true_grid(st), section=None)
    return load


class _Model:
    def __init__(self, fn):
        self.fn = fn

    def predict(self, obs, deterministic=True):
        return np.array(self.fn(obs, deterministic)), None


# ------------------------------------------------------------------------------------------------ split
def test_split_holds_out_the_40_test_storey_draws():
    sp = _split()
    test, val, train = sp["test"], sp["val"], sp["train"]
    assert test == I.select_storeys(40, 0) and list(IT.held_out()) == test
    allp = I.formwork_deck_storeys()
    assert len(test) == 40 and len(val) == IT.VAL_N == 24 and len(train) == 96
    assert not (set(test) & set(val)) and not (set(test) & set(train)) and not (set(val) & set(train))
    assert sorted(test + val + train) == sorted(allp)
    assert dict(collections.Counter(st for _, st in val)) == {3: 4, 4: 8, 5: 12}      # 1/5 of each storey's pool
    assert dict(collections.Counter(st for _, st in train)) == {3: 16, 4: 32, 5: 48}
    assert val == sorted(val) and train == sorted(train)
    for name in ("test", "val", "train"):
        keys = "".join(f"{d}_s{st}\n" for d, st in sp[name])
        assert sp["sha16"][name] == hashlib.sha256(keys.encode("utf-8")).hexdigest()[:16] == IT.list_sha16(sp[name])
    again = IT.split()
    assert again == sp
    other = IT.split(seed=IT.VAL_SEED + 1)
    assert other["test"] == test and other["val"] != val and sorted(other["val"] + other["train"]) == sorted(
        val + train)


def test_load_train_storey_refuses_every_held_out_storey_draw(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("dr_isaac.load_storey must not be called for a held-out storey-draw")
    monkeypatch.setattr(I, "load_storey", boom)
    for draw, st in IT.held_out():
        with pytest.raises(ValueError, match=f"{draw}.*{st}.*held out"):
            IT.load_train_storey(draw, st)
        with pytest.raises(ValueError, match="held out"):
            IT.cached_train_storey(draw, st)


def test_held_out_refuses_a_list_other_than_the_pre_registered_one(monkeypatch):
    """Fix round item 1: held_out() compares the sha16 of select_storeys' list with the change 5 test hash and
    refuses a mismatch, naming both hashes, before any load or flight."""
    with open(IT.PROTOCOL_DOC, "rb") as fh:
        doc = fh.read().decode("utf-8")
    assert IT.TEST_SHA16 == "262f60b6f050d900"
    assert f"test {IT.TEST_SHA16}" in doc and f"Test (40, sha16 {IT.TEST_SHA16}" in doc
    assert IT.list_sha16(IT.held_out()) == IT.TEST_SHA16
    train = _split()["train"]
    other = list(IT.held_out())[1:] + [train[0]]
    bad = IT.list_sha16(other)

    def boom(*a, **k):
        raise AssertionError("dr_isaac.load_storey must not be called after a test-list mismatch")
    calls = []
    monkeypatch.setattr(I, "load_storey", boom)
    monkeypatch.setattr(IT, "cached_train_storey", _fake_loader(calls))
    monkeypatch.setattr(I, "select_storeys", lambda *a, **k: list(other))
    IT.held_out.cache_clear()
    try:
        with pytest.raises(ValueError, match=f"{bad}.*{IT.TEST_SHA16}"):
            IT.held_out()
        with pytest.raises(ValueError, match=f"{bad}.*{IT.TEST_SHA16}"):
            IT.load_train_storey(*train[1])
        with pytest.raises(ValueError, match=IT.TEST_SHA16):
            IT.split()
        with pytest.raises(ValueError, match=IT.TEST_SHA16):
            IT.evaluate(_Model(lambda o, d: 0), train[:1], "e2e_isaac_ft")
        assert calls == []
    finally:
        IT.held_out.cache_clear()


def test_training_source_draws_only_its_keys_and_refuses_held_out_keys():
    sp = _split()
    with pytest.raises(ValueError, match="held out"):
        IT.IsaacStoreys(sp["train"][:3] + [sp["test"][5]])
    with pytest.raises(ValueError, match="empty"):
        IT.IsaacStoreys([])
    calls = []
    keys = [("da", 3), ("db", 4), ("dc", 5)]
    src = IT.IsaacStoreys(keys, reuse_steps=10, loader=_fake_loader(calls), held=())
    rng = np.random.default_rng(0)
    first = src(rng)
    assert src(rng) is first                        # kept until reuse_steps environment steps were flown on it
    src.used = 10
    seen = {first.key}
    for _ in range(40):
        src.used = 10
        seen.add(src(rng).key)
    assert seen == {f"{d}_s{st}" for d, st in keys} and set(calls) <= set(keys)
    d = src.describe()
    assert d["n_keys"] == 3 and d["keys_sha16"] == IT.list_sha16(keys) and d["reuse_steps"] == 10


def test_default_training_source_is_the_training_list():
    src = IT._env_kwargs("e2e_isaac_ft", None)["source"]
    assert list(src.keys) == _split()["train"] and src.reuse_steps == IT.REUSE_STEPS == T.E2E_REUSE_STEPS


# ------------------------------------------------------------------------------------------------ sensor
def _seg_set(segs):
    return {tuple(sorted([tuple(np.round(s[:2], 9)), tuple(np.round(s[2:4], 9))])) for s in segs}


def test_section_segments_of_hand_triangles():
    z = 1.5
    quad = np.array([[[0, 0, 0], [1, 0, 0], [1, 0, 3]], [[0, 0, 0], [1, 0, 3], [0, 0, 3]]], float)
    above = np.array([[[0, 0, 2], [1, 0, 2], [0, 1, 3]]], float)
    flat = np.array([[[0, 0, z], [1, 0, z], [0, 1, z]]], float)
    edge = np.array([[[2, 0, z], [3, 0, z], [2.5, 0, 3]]], float)
    touch = np.array([[[4, 0, z], [5, 0, 3], [4, 1, 3]]], float)
    vertex_cross = np.array([[[6, 0, z], [7, 0, 1], [7, 1, 2]]], float)
    segs = IT.section_segments(np.concatenate([quad, above, flat, edge, touch, vertex_cross]), z)
    assert segs.shape[1] == 6
    got = _seg_set(segs)
    assert ((2.0, 0.0), (3.0, 0.0)) in got and ((6.0, 0.0), (7.0, 0.5)) in got
    rest = got - {((2.0, 0.0), (3.0, 0.0)), ((6.0, 0.0), (7.0, 0.5))}
    assert len(rest) == 2 and all(a[1] == b[1] == 0.0 for a, b in rest)            # the quad's two pieces at y 0
    xs = sorted(v for a, b in rest for v in (a[0], b[0]))
    assert xs[0] == 0.0 and xs[-1] == 1.0
    assert IT.section_segments(np.zeros((0, 3, 3)), z).shape == (0, 6)


def test_fast_scan_outline_rule_without_triangles():
    outline = _rect(0, 0, 10, 4)
    sec = IT.Section.of(np.zeros((0, 6)), outline, 1.5)
    r = IT.fast_scan(sec, (2.0, 1.0), n_beams=4)
    assert np.allclose(r, [6.0, 3.0, 2.0, 1.0])                  # +x capped at 6 m, +y 3 m, -x 2 m, -y 1 m
    assert np.array_equal(IT.fast_scan(sec, (11.0, 1.0)), np.zeros(360))         # outside the outline: zeros
    assert np.array_equal(IT.fast_scan(sec, (0.0, 1.0)), np.zeros(360))          # on the outline: not inside


def _box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    tris = []
    for a, b, c, d in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
        tris += [[v[a], v[b], v[c]], [v[a], v[c], v[d]]]
    return np.array(tris)


def _toy_isaac():
    """U-shaped outline with a notch, floor top 3.0 m, a column box, a slanted pipe and a floor plate with a hole."""
    import labels
    import raycast
    ft = 3.0
    outline = np.array([[0, 0], [10, 0], [10, 10], [6, 10], [6, 6], [4, 6], [4, 10], [0, 10]], float)
    plate = np.array([[[0, 0, ft], [10, 0, ft], [10, 10, ft]], [[0, 0, ft], [10, 10, ft], [0, 10, ft]]], float)
    pipe = np.array([[[2.0, 5.0, ft], [2.6, 5.4, ft + 3.0], [2.3, 5.0, ft]],
                     [[7.0, 7.0, ft + 1.0], [7.5, 8.0, ft + 2.0], [7.9, 7.1, ft + 1.2]]], float)
    groups = [(7, labels.CODE["column"], _box(7.8, 1.8, ft, 8.2, 2.2, ft + 3.0)),
              (8, labels.CODE["slab"], np.concatenate([plate, _box(1.0, 2.0, ft - 0.3, 3.0, 4.0, ft)])),
              (9, labels.CODE["prop"], pipe)]
    meshes = raycast.SceneMeshes.from_groups(groups, [], [], 0.0)
    col = _rect(7.8, 1.8, 8.2, 2.2)
    st = W.Storey(outline=outline, columns=[col], column_ids=["K0"], obstacles=[], start=np.array([2.0, 8.0]),
                  level=I.LEVEL, seed=0, meta={"floor_top": ft})
    return I.IsaacStorey(key="toy_s1", draw="toy", storey_index=1, floor_top=ft, storey=st, true=W.true_grid(st),
                         meshes=meshes, truth={"K0": "formwork"}, pier={"K0": False})


def test_fast_scan_equals_mesh_scan_on_a_toy_storey():
    toy = _toy_isaac()
    rec = IT.train_storey_of(toy)
    rng = np.random.default_rng(3)
    poses = np.r_[rng.uniform(-1.0, 11.0, (60, 2)), [[2.0, 3.0], [5.0, 8.0], [7.6, 2.0], [2.0, 8.0]]]
    hits = 0
    for xy in poses:
        m, f = I.mesh_scan(toy, xy), IT.fast_scan(rec.section, xy)
        assert np.max(np.abs(m - f)) <= IT.SENSOR_TOL_M
        hits += int(np.count_nonzero(f < np.minimum(I.outline_ranges(toy.storey.outline, xy, W.beam_angles()), 6.0)
                                     - 1e-6))
    assert hits >= 20                                  # the toy's column and pipe are actually hit


def test_fast_scan_equals_mesh_scan_on_isaac_storey_draws():
    """Brief requirement 2: 3 training-pool storey-draws (storeys 3, 4, 5), 40 poses each (30 plan-free cell
    centres jittered by up to 5 cm, 10 uniform in the outline's box grown by 1 m), every beam within
    SENSOR_TOL_M = 1e-9 m of dr_isaac.mesh_scan (measured about 1e-13 m)."""
    rng = np.random.default_rng(0)
    worst, outside, hit = 0.0, 0, 0
    for draw, st in _pool_picks():
        s = _isaac(draw, st)
        rec = IT.train_storey_of(s)
        free = np.argwhere(s.true.plan_free)
        poses = s.true.cell_to_world(free[rng.choice(len(free), 30, replace=False)]) + rng.uniform(-0.05, 0.05,
                                                                                                    (30, 2))
        lo, hi = s.storey.outline.min(0), s.storey.outline.max(0)
        poses = np.r_[poses, rng.uniform(lo - 1.0, hi + 1.0, (10, 2))]
        for xy in poses:
            m, f = I.mesh_scan(s, xy), rec.scan(xy)
            worst = max(worst, float(np.max(np.abs(m - f))))
            outside += int(not f.any())
            hit += int(np.count_nonzero(f < np.minimum(I.outline_ranges(s.storey.outline, xy, W.beam_angles()),
                                                       6.0) - 1e-6))
    assert worst <= IT.SENSOR_TOL_M
    assert outside >= 1 and hit >= 1000


# Constructed poses on the lines of drawn faces of c065_d07_s4 (a training storey-draw) where the two sensors differ on
# the beam along the line (report, fix round item 2): ((x, y), unit normal of the line).
_FACE_LINE_POSES = (((43.37048167966994, 28.331031799316406), (0.0, 1.0)),
                    ((27.111244201660156, 38.91366153256174), (1.0, 0.0)),
                    ((34.23195266723633, 33.75764957778094), (1.0, 0.0)))


def test_fast_scan_equals_mesh_scan_off_the_lines_of_drawn_faces():
    """Fix round item 2: the equality claim holds at poses off the lines of drawn faces. Poses on the lines of
    axis-aligned section segments of c065_d07_s4 (30 drawn plan-free ones and the 3 _FACE_LINE_POSES), each moved off
    the line by 1e-6 or 1e-4 m to either side: every beam within SENSOR_TOL_M of dr_isaac.mesh_scan. On the line
    itself both sensors are ill-conditioned on the beam along it and may differ; that case is not asserted."""
    s = _isaac("c065_d07", 4)
    rec = IT.train_storey_of(s)
    S = rec.section.segments
    rows, cols = s.true.plan_free.shape
    rng = np.random.default_rng(5)
    on = [(np.array(p), np.array(n)) for p, n in _FACE_LINE_POSES]
    for j in rng.permutation(np.flatnonzero((S[:, 1] == S[:, 3]) | (S[:, 0] == S[:, 2]))):
        horiz = bool(S[j, 1] == S[j, 3])
        xy = np.array([S[j, 0] + rng.uniform(-3, 3), S[j, 1]] if horiz else [S[j, 0], S[j, 1] + rng.uniform(-3, 3)])
        r, c = s.true.world_to_cell(xy)
        if 0 <= r < rows and 0 <= c < cols and s.true.plan_free[r, c]:
            on.append((xy, np.array([0.0, 1.0] if horiz else [1.0, 0.0])))
        if len(on) == 33:
            break
    worst, hit = 0.0, 0
    for xy, nrm in on:
        for dlt in (1e-6, -1e-6, 1e-4, -1e-4):
            p = xy + dlt * nrm
            m, f = I.mesh_scan(s, p), rec.scan(p)
            worst = max(worst, float(np.max(np.abs(m - f))))
            hit += int(np.count_nonzero(f < np.minimum(I.outline_ranges(s.storey.outline, p, W.beam_angles()), 6.0)
                                        - 1e-6))
    assert len(on) == 33 and worst <= IT.SENSOR_TOL_M and hit >= 1000


def test_fast_sensor_flight_equals_mesh_sensor_flight():
    draw, st = _pool_picks()[0]
    s = _isaac(draw, st)
    rec = IT.train_storey_of(s)
    a = P.run_greedy(s.storey, 150, episode_kwargs={"true": s.true, "scan_fn": functools.partial(I.mesh_scan, s)})
    b = P.run_greedy(rec.storey, 150, episode_kwargs={"true": rec.true, "scan_fn": rec.scan})
    assert a["path"] == b["path"] and a["view_log"] == b["view_log"] and a["moves"] > 50
    assert a["known_frac"] == b["known_frac"]


def test_train_storey_keeps_the_storey_and_drops_the_meshes():
    draw, st = _pool_picks()[1]
    s = _isaac(draw, st)
    rec = IT.train_storey_of(s)
    assert rec.key == s.key and rec.storey is s.storey and rec.true is s.true
    assert W.true_grid(rec.storey) is rec.true and not hasattr(rec, "meshes")
    assert rec.section.segments.shape[1] == 6 and len(rec.section.segments) > 1000
    assert rec.section.z == s.floor_top + I.FLIGHT_H_M


# ------------------------------------------------------------------------------------------------ environment
def test_isaac_env_has_the_e2e_mask_long_spaces_and_flies_the_record_sensor():
    calls = []
    src = IT.IsaacStoreys([("da", 3), ("db", 4)], reuse_steps=5, loader=_fake_loader(calls), held=())
    env = IT.IsaacNavEnv(src)
    ref = E.NavEnv(**P.E2E_ENV["e2e_mask_long"])
    assert env.observation_space == ref.observation_space and env.action_space == ref.action_space
    for k, v in P.E2E_ENV["e2e_mask_long"].items():
        assert getattr(env, k) == v
    obs, info = env.reset(seed=4)
    assert env.observation_space.contains(obs) and info["key"] == env.record.key
    assert env.ep.scan_fn == env.record.scan and env.ep.true is env.record.true
    used = src.used
    for _ in range(3):
        env.step(0)
    assert src.used == used + 3


def test_isaac_env_reset_is_seeded():
    def keys(seed):
        src = IT.IsaacStoreys([("da", 3), ("db", 4), ("dc", 5)], reuse_steps=0, loader=_fake_loader([]), held=())
        env = IT.IsaacNavEnv(src)
        out = [env.reset(seed=seed)[1]["key"]]
        out += [env.reset()[1]["key"] for _ in range(11)]
        return out
    a, b, c = keys(7), keys(7), keys(8)
    assert a == b and a != c and len(set(a)) > 1


def test_init_weights_load_into_the_isaac_policy():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    import dr_il
    src = IT.IsaacStoreys([("da", 3)], reuse_steps=0, loader=_fake_loader([]), held=())
    venv = DummyVecEnv([lambda: IT.IsaacNavEnv(src)])
    cfg = IT.PROTOCOL["e2e_isaac_ft"]
    model = PPO(cfg["policy"], venv, seed=0, device="cpu", policy_kwargs=cfg["policy_kwargs"],
                **dict(T.PPO_KW, **cfg["ppo"]))
    assert os.path.isfile(cfg["init"])
    dr_il.load_policy_weights(model, cfg["init"])
    base = PPO.load(cfg["init"], device="cpu")
    obs = venv.reset()
    a1, _ = model.predict(obs, deterministic=True)
    a2, _ = base.predict(obs, deterministic=True)
    assert np.array_equal(a1, a2)
    venv.close()


def test_protocol_arms_fly_e2e_mask_long_settings():
    long_cfg = T.PROTOCOL["e2e_mask_long"]
    ft, sc = IT.PROTOCOL["e2e_isaac_ft"], IT.PROTOCOL["e2e_isaac_scratch"]
    for cfg in (ft, sc):
        assert cfg["ppo"] == long_cfg["ppo"] and cfg["policy"] is long_cfg["policy"]
        assert cfg["policy_kwargs"] == long_cfg["policy_kwargs"] and cfg["reuse_steps"] == long_cfg["reuse_steps"]
    assert os.path.normcase(ft["init"]) == os.path.normcase(T.model_paths("e2e_mask_long", 0)[0])
    assert sc["init"] is None and ft["steps"] == 2_000_000 and sc["steps"] == 8_000_000
    assert ft["n_envs"] == sc["n_envs"] == 16 and ft["actor_warmup"] == 100_000 and sc["actor_warmup"] == 0
    assert IT.ENV_SETTINGS == P.E2E_ENV["e2e_mask_long"] and not set(IT.ARMS) & set(T.PROTOCOL)
    for arm in IT.ARMS:                 # registered in dr_policies only after the change 4 runs end (additive)
        assert P.E2E_ENV.get(arm, IT.ENV_SETTINGS) == IT.ENV_SETTINGS


# ------------------------------------------------------------------------------------------------ training
def test_train_refuses_without_the_protocol_doc(monkeypatch, tmp_path):
    monkeypatch.setattr(IT, "PROTOCOL_DOC", str(tmp_path / "missing.md"))
    with pytest.raises(FileNotFoundError, match="pre-regist"):
        IT.train("e2e_isaac_ft", 0, out_dir=str(tmp_path / "m"), total_steps=64, n_envs=1)
    assert not (tmp_path / "m").exists()


def test_train_writes_once_with_split_init_and_sensor(monkeypatch, tmp_path):
    doc = tmp_path / "change5.md"
    doc.write_bytes(b"# protocol\n")
    monkeypatch.setattr(IT, "PROTOCOL_DOC", str(doc))
    calls = []
    src = IT.IsaacStoreys([("da", 3), ("db", 4)], reuse_steps=20, loader=_fake_loader(calls), held=())
    out = str(tmp_path / "models")
    log = IT.train("e2e_isaac_ft", 0, out_dir=out, total_steps=600, n_envs=1, vec="dummy",
                   env_kwargs={"source": src}, progress=False, actor_warmup=256, checkpoint_every=512)
    mp, lp = IT.model_paths("e2e_isaac_ft", 0, out)
    assert os.path.isfile(mp) and os.path.isfile(lp)
    with open(lp, "rb") as fh:
        raw = fh.read()
    assert b"\r\n" not in raw and json.loads(raw.decode("utf-8")) == log
    assert log["format"] == IT.TRAIN_FORMAT and log["arm"] == "e2e_isaac_ft" and log["steps"] >= 600
    assert log["protocol_settings"] is False and log["protocol_doc_sha16"] == T.sha16(str(doc))
    assert log["steps_chosen"] == 600 and log["steps_allowed"] == [2_000_000, 4_000_000]
    assert log["init"]["sha16"] == T.sha16(IT.PROTOCOL["e2e_isaac_ft"]["init"])
    assert log["init"]["actor_warmup"] == 256 and log["init"]["unfrozen_at"] is not None
    assert log["env"]["source"]["keys_sha16"] == IT.list_sha16([("da", 3), ("db", 4)])
    assert log["env"]["settings"] == P.E2E_ENV["e2e_mask_long"] and log["env"]["sensor"] == IT.SENSOR_NAME
    assert log["split_sha16"] == _split()["sha16"] and "dr_isaac_train.py" in log["code_sha16"]
    assert log["curve"]["t"] and set(calls) <= {("da", 3), ("db", 4)}
    assert sorted(os.listdir(os.path.join(out, "checkpoints"))) == ["e2e_isaac_ft_seed0_1024_steps.zip",
                                                                    "e2e_isaac_ft_seed0_512_steps.zip"]
    with pytest.raises(FileExistsError):
        IT.train("e2e_isaac_ft", 0, out_dir=out, total_steps=600, n_envs=1, vec="dummy",
                 env_kwargs={"source": src}, progress=False)


def test_cli_models_folder_takes_only_protocol_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(IT, "MODELS_OUT", str(tmp_path / "models"))
    with pytest.raises(SystemExit, match="protocol settings"):
        IT.main(["train", "--arm", "e2e_isaac_ft", "--seed", "0", "--steps", "1000"])
    with pytest.raises(SystemExit, match="protocol settings"):
        IT.main(["train", "--arm", "e2e_isaac_ft", "--seed", "0", "--actor-warmup", "5"])
    assert not (tmp_path / "models").exists()


def test_cli_models_folder_takes_both_pre_registered_step_counts(monkeypatch, tmp_path):
    """Fix round item 4: change 5 lets the user pick 2,000,000 or 4,000,000 steps for e2e_isaac_ft; the protocol
    folder takes exactly those (none given: 2,000,000), refuses any other count, and the train log records the
    chosen value (steps_chosen, checked in test_train_writes_once_with_split_init_and_sensor)."""
    monkeypatch.setattr(IT, "MODELS_OUT", str(tmp_path / "models"))
    got, lines = [], []

    def fake_train(arm, seed, **kw):
        got.append((arm, kw["total_steps"], kw["out_dir"]))
        steps = IT.PROTOCOL[arm]["steps"] if kw["total_steps"] is None else kw["total_steps"]
        return {"steps": steps + 7040, "steps_chosen": steps, "wall_s": 1.0, "steps_per_s": 1.0, "n_envs": 16,
                "device": "cpu", "updates": []}
    monkeypatch.setattr(IT, "train", fake_train)
    monkeypatch.setattr(T, "log_line", lines.append)
    assert IT.PROTOCOL["e2e_isaac_ft"]["steps_allowed"] == (2_000_000, 4_000_000)
    assert IT.PROTOCOL["e2e_isaac_scratch"]["steps_allowed"] == (8_000_000,)
    for steps in ("2000000", "4000000"):
        IT.main(["train", "--arm", "e2e_isaac_ft", "--seed", "0", "--steps", steps])
    IT.main(["train", "--arm", "e2e_isaac_ft", "--seed", "0"])
    mo = str(tmp_path / "models")
    assert got == [("e2e_isaac_ft", 2_000_000, mo), ("e2e_isaac_ft", 4_000_000, mo), ("e2e_isaac_ft", None, mo)]
    assert len(lines) == 3 and "steps chosen 4000000" in lines[1]          # the pick, not the rollout-rounded total
    for arm, steps in (("e2e_isaac_ft", "3000000"), ("e2e_isaac_ft", "8000000"), ("e2e_isaac_scratch", "4000000")):
        with pytest.raises(SystemExit, match="protocol settings"):
            IT.main(["train", "--arm", arm, "--seed", "0", "--steps", steps])
    assert len(got) == 3 and not (tmp_path / "models").exists()
    assert IT.protocol_settings("e2e_isaac_ft", 2_000_000, 16) and IT.protocol_settings("e2e_isaac_ft", 4_000_000, 16)
    assert IT.protocol_settings("e2e_isaac_scratch", 8_000_000, 16)
    assert not IT.protocol_settings("e2e_isaac_ft", 3_000_000, 16)
    assert not IT.protocol_settings("e2e_isaac_ft", 4_000_000, 8)
    assert not IT.protocol_settings("e2e_isaac_ft", 4_000_000, 16, actor_warmup=5)


# ------------------------------------------------------------------------------------------------ evaluation
def test_evaluate_refuses_a_held_out_storey_draw_before_any_flight(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(IT, "cached_train_storey", _fake_loader(calls))
    pick = _split()["val"][:1] + [_split()["test"][0]]
    with pytest.raises(ValueError, match="held out"):
        IT.evaluate(_Model(lambda o, d: 0), pick, "e2e_isaac_ft")
    assert calls == []


def test_evaluate_rows_name_the_arm_and_repeat(monkeypatch):
    calls = []
    monkeypatch.setattr(IT, "cached_train_storey", _fake_loader(calls))
    monkeypatch.setattr(IT, "held_out", lambda: ())
    pairs = [("da", 3), ("db", 4)]

    def sample(obs, det):
        import torch
        return 0 if det else int(torch.randint(0, 8, (1,)).item())
    m = _Model(sample)
    rows = IT.evaluate(m, pairs, "e2e_isaac_ft", budget=40)
    assert [r["storey_seed"] for r in rows] == [0, 1] and all(r["policy"] == "e2e_isaac_ft" for r in rows)
    assert all(r["level"] == IT.LEVEL_VAL and r["seed"] == 0 and r["sample_seed"] is None for r in rows)
    assert [r["key"] for r in rows] == ["da_s3", "db_s4"] and all(r["budget"] == 40 for r in rows)
    s1 = IT.evaluate(m, pairs, "e2e_isaac_ft", deterministic=False, budget=40)
    s2 = IT.evaluate(m, pairs, "e2e_isaac_ft", deterministic=False, budget=40)
    assert [r["path_m"] for r in s1] == [r["path_m"] for r in s2]
    assert [r["sample_seed"] for r in s1] == [T.sample_seed("e2e_isaac_ft", 0, IT.LEVEL_VAL, i) for i in (0, 1)]


def test_eval_run_writes_once(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(IT, "cached_train_storey", _fake_loader(calls))
    monkeypatch.setattr(IT, "held_out", lambda: ())
    monkeypatch.setattr(IT, "split", lambda *a, **k: {"val": [("da", 3), ("db", 4), ("dc", 5)], "train": [],
                                                      "test": [], "sha16": {}})
    model = IT.PROTOCOL["e2e_isaac_ft"]["init"]
    doc = IT.eval_run(model, "smoke_val", "val", first=2, arm="e2e_isaac_ft", out_dir=str(tmp_path), budget=30)
    path = tmp_path / "smoke_val.json"
    assert json.loads(path.read_bytes().decode("utf-8")) == doc
    assert doc["pairs"] == ["da_s3", "db_s4"] and doc["deterministic"] is True and len(doc["rows"]) == 2
    assert doc["model"]["sha16"] == T.sha16(model) and doc["sensor"] == IT.SENSOR_NAME
    assert 0.0 <= doc["coverage"] <= 1.0
    with pytest.raises(FileExistsError):
        IT.eval_run(model, "smoke_val", "val", first=2, arm="e2e_isaac_ft", out_dir=str(tmp_path), budget=30)
