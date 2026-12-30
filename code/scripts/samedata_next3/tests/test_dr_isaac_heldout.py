"""Tests of dr_isaac_heldout.py (addendum C change 5, amendment 2: the one-shot confirmatory flight).

Nothing is flown and no storey-draw is loaded: the selection returns 40 made-up storey-draws, dr_isaac's episode
function and dr_train's evaluate are replaced by fakes that give synthetic rows, and the tuning record is a small one
under tmp_path. dr_isaac.nav_run, dr_isaac.score_docs, dr_train's eval command, the held-out guard and the selection
rule are the real ones. All outputs go to tmp_path, and the functions that write LOG.md raise.
"""
import json
import multiprocessing
import os
import runpy
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_isaac as I  # noqa: E402
import dr_isaac_heldout as H  # noqa: E402
import dr_isaac_train as D  # noqa: E402
import dr_isaac_tune as TU  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402

NAME = "e2e_isaac_ft"
BASE = "e2e_mask_long"
MEM = "e2e_mask_mem"
FAKE_40 = [(f"x{i:03d}_d00", 2 + i % 4) for i in range(40)]
REST = {"columns_total": 12, "views_per_column": 1.0, "steps": 100, "unreachable": 2, "completed": False}
POLICY_NAMES = "__import__('dr_policies').POLICIES"


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path):
    """Outputs and tuning record under tmp_path, a made-up held-out list, no flights, no loads, no LOG.md."""
    def never(*a, **k):
        raise AssertionError("a test reached a real flight, a storey-draw load or LOG.md")
    for mod, name in ((I, "load_storey"), (I, "run_episode"), (I, "_load_model"), (T, "evaluate"), (T, "log_line"),
                      (TU, "_log_line"), (I.paths, "log_line")):
        monkeypatch.setattr(mod, name, never)
    monkeypatch.setattr(H, "OUT", str(tmp_path / "heldout"))
    monkeypatch.setattr(H, "BASE_DOCS", {m: str(tmp_path / f"base_{m}.json") for m in H.MODES})
    monkeypatch.setattr(TU, "TUNING_OUT", str(tmp_path / "tuning"))
    monkeypatch.setattr(I, "select_storeys", lambda n=40, seed=0, dataset=I.DATASET: list(FAKE_40))
    monkeypatch.setattr(D, "TEST_SHA16", D.list_sha16(FAKE_40))
    D.held_out.cache_clear()
    yield
    D.held_out.cache_clear()


def _attempt(tmp_path, attempt, covs, obs=BASE, **row):
    """An attempt with one model per coverage: config.json, train.json, the model files and its record rows."""
    folder = tmp_path / "tuning" / attempt
    folder.mkdir(parents=True)
    models, rows = [], []
    for k, cov in enumerate(covs, 1):
        path = folder / f"ckpt_{k}.zip"
        path.write_bytes(f"{attempt} {k}".encode())
        models.append({"name": f"ckpt_{k}", "path": str(path), "sha16": T.sha16(str(path)), "steps": k})
        rows.append(dict({"attempt": attempt, "model": f"ckpt_{k}", "steps": k, "full": True, "budget": None,
                          "det_coverage": cov, "model_sha16": models[-1]["sha16"]}, **row))
    (folder / "config.json").write_bytes(json.dumps({"id": attempt, "obs": obs}).encode())
    (folder / "train.json").write_bytes(json.dumps({"models": models}).encode())
    _record(tmp_path, rows)
    return models


def _record(tmp_path, rows):
    with open(tmp_path / "tuning" / "record.jsonl", "ab") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows).encode())


def _not_validated(tmp_path, attempt, state, saved=True):
    """An attempt without validation rows, with one saved checkpoint or none: "running" (no document yet), "failed"
    (failed.json and the record row of dr_isaac_tune.run_attempt) or "finished" (train.json)."""
    folder = tmp_path / "tuning" / attempt
    (folder / "checkpoints").mkdir(parents=True)
    if saved:
        (folder / "checkpoints" / "ckpt_500000_steps.zip").write_bytes(attempt.encode())
    models = TU._checkpoints(str(folder / "checkpoints"))
    if state == "failed":
        (folder / "failed.json").write_bytes(json.dumps({"checkpoints": models}).encode())
        _record(tmp_path, [{"attempt": attempt, "model": "failed", "failed": True, "full": False, "budget": None,
                            "det_coverage": None}])
    elif state == "finished":
        (folder / "train.json").write_bytes(json.dumps({"models": models}).encode())


def _fake_episode(viewed, fail=(), flown=None):
    """Stand-in of dr_isaac._nav_episode: viewed(mode, index) of 10 reachable columns; raises for indices in fail."""
    def episode(state, task):
        ident, i = task["ident"], task["ident"]["storey_seed"]
        assert ident["policy"] == NAME and (ident["draw"], ident["storey"]) == FAKE_40[i]
        if i in fail:
            raise RuntimeError("the power went out")
        n = viewed("det" if ident["deterministic"] else "samp", i)
        ids = [f"C{k}" for k in range(10)]
        res = {**REST, "fingerprint": f"fp{i}", "columns_reachable": 10, "columns_viewed": n, "path_m": 100.0 + i,
               "refused": i % 2, "refused_sensor_mismatch": 1 if i == 1 else 0, "success": False,
               "views": [{"column": c} for c in ids[:n]]}
        I.write_new_json(task["path"], dict(ident, model=task["model"], seconds=1.0, code_sha16=I._code_hashes(),
                                            reachable=ids, piers=ids[:4], result=res))
        if flown is not None:
            flown.append(i)
        return task["path"]
    return episode


def _nine(mode, i):
    return 9


def _fake_evaluate(calls, viewed=8):
    def evaluate(policies, storeys, seeds=(0,), models_dir=None, workers=1, deterministic=True, progress=False):
        calls.append({"policies": policies, "models_dir": models_dir, "det": deterministic, "workers": workers})
        return [{"policy": NAME, "seed": 0, "level": lv, "storey_seed": s, "columns_reachable": 10,
                 "columns_viewed": viewed, "refused": 0} for s, lv in storeys]
    return evaluate


def _base_doc(mode, policies, viewed):
    """A change 4 run document on the same 40 storey-draws."""
    rows = [{"policy": p, "seed": 0, "level": "isaac", "storey_seed": i, "key": f"{d}_s{st}", "draw": d, "storey": st,
             "fingerprint": f"fp{i}", "columns_reachable": 10, "columns_viewed": viewed[p], "path_m": 90.0 + i,
             "refused": 0, "success": False} for p in policies for i, (d, st) in enumerate(FAKE_40)]
    return {"deterministic": mode == "det", "rows": rows, "code_sha16": I._code_hashes()}


def _files(folder):
    return sorted(os.path.relpath(os.path.join(r, f), folder) for r, _d, fs in os.walk(folder) for f in fs)


# ------------------------------------------------------------------------------------------------ registration
def _unregister(monkeypatch):
    monkeypatch.setattr(P, "POLICIES", tuple(p for p in P.POLICIES if p != NAME))
    monkeypatch.setattr(P, "LEARNED", tuple(p for p in P.LEARNED if p != NAME))
    monkeypatch.setattr(P, "E2E_ENV", {k: v for k, v in P.E2E_ENV.items() if k != NAME})


def test_registration_is_idempotent_and_flies_the_settings_of_e2e_mask_long(monkeypatch):
    for _ in range(2):
        H.register()
        assert P.POLICIES.count(NAME) == 1 and P.LEARNED.count(NAME) == 1
        assert P.E2E_ENV[NAME] == P.E2E_ENV[BASE] and P.E2E_ENV[NAME] is not P.E2E_ENV[BASE]
    before = [p for p in P.POLICIES if p != NAME]
    _unregister(monkeypatch)
    H.register()
    assert list(P.POLICIES) == before + [NAME]
    P.E2E_ENV[NAME] = {"shaping": 0.0}
    with pytest.raises(ValueError, match="other settings"):
        H.register()


def test_a_worker_that_imports_the_script_as_its_main_file_registers_the_name(monkeypatch):
    _unregister(monkeypatch)
    runpy.run_path(H.__file__, run_name="__mp_main__")            # what a spawned worker does with a script's file
    assert P.POLICIES.count(NAME) == 1 and P.LEARNED.count(NAME) == 1 and P.E2E_ENV[NAME] == P.E2E_ENV[BASE]


def _in_worker(init, initargs=(), expr=POLICY_NAMES):
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), initializer=init,
                             initargs=initargs) as ex:
        return ex.submit(eval, expr).result(timeout=240)


def test_registration_reaches_spawned_workers_only_through_the_hooks():
    plain = I._init_nav_worker, I.write_new_json, T._init_worker, T.json_bytes
    assert NAME not in _in_worker(I._init_nav_worker)             # the control: dr_isaac's own worker lacks it
    with H._hooks({"tool": "test"}):
        nav, planar = I._init_nav_worker, T._init_worker          # what dr_isaac._fly and dr_train.evaluate pass on
    assert _in_worker(nav).count(NAME) == 1
    assert _in_worker(planar, ("no_models", True)).count(NAME) == 1
    assert (I._init_nav_worker, I.write_new_json, T._init_worker, T.json_bytes) == plain


def test_the_selected_profile_reaches_this_process_and_spawned_workers_and_is_undone(monkeypatch):
    settings = f"__import__('dr_policies').E2E_ENV[{NAME!r}].get('memory_features', False)"
    monkeypatch.setattr(sys.modules["__main__"], "__spec__", None)          # as python dr_isaac_heldout.py: a second
    monkeypatch.setattr(sys.modules["__main__"], "__file__", H.__file__)    # import registers the default first
    for obs in (MEM, BASE):
        with H._hooks({"tool": "test", "selection": {"obs": obs}}):
            nav, planar = I._init_nav_worker, T._init_worker
            assert P.E2E_ENV[NAME] == P.E2E_ENV[obs]
            H.register()                                          # importing the module again keeps the profile
            assert P.E2E_ENV[NAME] == P.E2E_ENV[obs]
        assert P.E2E_ENV[NAME] == P.E2E_ENV[BASE]
        assert _in_worker(nav, expr=settings) is (obs == MEM)
        assert _in_worker(planar, ("no_models", True), settings) is (obs == MEM)
    with pytest.raises(ValueError, match="one of the profiles"):
        H.register("e2e_mask_ms")


def test_a_document_written_by_a_spawned_worker_carries_the_block(tmp_path):
    path = str(tmp_path / "episode.json")
    with H._hooks({"tool": "test"}):
        nav = I._init_nav_worker
    _in_worker(nav, expr=f"__import__('dr_isaac').write_new_json({path!r}, {{'a': 1}})")
    assert I._read_json(path) == {"a": 1, "heldout": {"tool": "test"}}


def test_registration_reaches_the_workers_of_the_script_once(monkeypatch):
    monkeypatch.setattr(sys.modules["__main__"], "__spec__", None)          # python dr_isaac_heldout.py: spawned
    monkeypatch.setattr(sys.modules["__main__"], "__file__", H.__file__)    # workers import this file as __mp_main__
    with H._hooks({"tool": "test"}):
        nav = I._init_nav_worker
    assert _in_worker(nav, expr="__import__('sys').modules['__mp_main__'].NAME") == NAME
    assert _in_worker(nav).count(NAME) == 1


# ------------------------------------------------------------------------------------------------ guard 1
def test_the_model_is_the_record_selection_and_a_user_stop_needs_the_flag(tmp_path):
    with pytest.raises(ValueError, match="no fully validated model"):
        H.select(True)
    models = _attempt(tmp_path, "a1", [0.5, 0.7, 0.6])
    with pytest.raises(ValueError, match="a1 ckpt_2 .*is below the target 0.90"):
        H.select()
    got = H.select(user_stop=True)
    assert got["rule"] == "user stop" and got["user_stop"] is True and got["row"]["model"] == "ckpt_2"
    assert got["model"]["sha16"] == models[1]["sha16"]
    _attempt(tmp_path, "a2", [0.95], full=False)                  # a smoke row never counts
    with pytest.raises(ValueError, match="a1 ckpt_2 .*is below the target 0.90"):
        H.select()
    _attempt(tmp_path, "a3", [0.90 - 1e-6, 0.90 - 1e-12, 0.97])   # rounding is absorbed, a real shortfall is not
    for flag in (False, True):
        got = H.select(flag)
        assert got["rule"] == "first at the target"
        assert (got["row"]["attempt"], got["row"]["model"]) == ("a3", "ckpt_2")


@pytest.mark.parametrize("state", ["running", "failed", "finished"])
def test_a_user_stop_waits_until_every_saved_model_is_validated(tmp_path, capsys, state):
    _attempt(tmp_path, "a1", [0.7])
    _not_validated(tmp_path, "a2", state)
    with pytest.raises(ValueError, match="a1 ckpt_1 .*never validated: a2 ckpt_500000"):
        H.fly("det", user_stop=True)
    assert not os.path.exists(H.OUT)
    with pytest.raises(SystemExit, match="no flight is allowed"):
        H.main(["plan", "--user-stop"])
    out = capsys.readouterr().out
    assert "selection: REFUSED: a1 ckpt_1" in out and "attempts not validated: a2" in out
    _record(tmp_path, [{"attempt": "a2", "model": "ckpt_500000", "full": True, "budget": None, "det_coverage": 0.6}])
    assert H.select(user_stop=True)["row"]["attempt"] == "a1"
    assert H.record_size()["attempts_not_validated"] == []


def test_the_first_model_at_the_target_does_not_wait_for_other_attempts(tmp_path):
    _attempt(tmp_path, "a1", [0.7, 0.92])
    _not_validated(tmp_path, "a2", "running")
    for flag in (False, True):
        assert H.select(flag)["row"]["model"] == "ckpt_2"


def test_attempts_without_a_saved_model_are_listed_but_do_not_block_a_user_stop(tmp_path):
    _attempt(tmp_path, "a1", [0.7])
    _not_validated(tmp_path, "a2", "failed", saved=False)
    _not_validated(tmp_path, "a3", "running", saved=False)
    assert H.select(user_stop=True)["row"]["attempt"] == "a1"
    assert H.record_size() == {"attempts": 2, "models": 1, "attempts_not_validated": ["a2", "a3"]}


def test_a_changed_model_file_is_refused(tmp_path):
    models = _attempt(tmp_path, "a1", [0.92])
    with open(models[0]["path"], "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError, match="the record has model sha16"):
        H.fly("det")
    assert not os.path.exists(H.OUT)


def test_another_observation_profile_is_refused(tmp_path):
    _attempt(tmp_path, "a1", [0.92], obs="e2e_mask_ms")
    with pytest.raises(ValueError, match="observation profile e2e_mask_ms"):
        H.select()


def test_an_e2e_mask_mem_attempt_flies_with_its_own_settings_in_both_modes(tmp_path, monkeypatch, capsys):
    _attempt(tmp_path, "a3", [0.92], obs=MEM)
    seen, fake = [], _fake_episode(_nine)

    def episode(state, task):
        seen.append(P.E2E_ENV[NAME] == P.E2E_ENV[MEM])
        return fake(state, task)

    def evaluate(*a, **k):
        seen.append(P.E2E_ENV[NAME] == P.E2E_ENV[MEM])
        return _fake_evaluate([])(*a, **k)
    monkeypatch.setattr(I, "_nav_episode", episode)
    monkeypatch.setattr(T, "evaluate", evaluate)
    assert H.select()["obs"] == MEM
    H.main(["plan"])
    assert "observation profile e2e_mask_mem" in capsys.readouterr().out
    docs = [H.fly("det"), H.fly("samp"), H.planar("det"), H.planar("samp")]
    assert all(d["heldout"]["selection"]["obs"] == MEM for d in docs)
    assert len(seen) == 82 and all(seen) and P.E2E_ENV[NAME] == P.E2E_ENV[BASE]


# ------------------------------------------------------------------------------------------------ guards 2 to 4
def test_one_shot_a_finished_flight_is_never_repeated_nor_followed_by_another_model(tmp_path, monkeypatch):
    models = _attempt(tmp_path, "a1", [0.6, 0.7])
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(_nine))
    with pytest.raises(ValueError, match="det flight comes first"):    # guard 4
        H.fly("samp", user_stop=True)
    assert not os.path.exists(H.OUT)
    doc = H.fly("det", user_stop=True)
    run = "ho_a1_ckpt_2"
    files = _files(H.OUT)
    assert len(files) == 42 and f"{run}_det.json" in files
    assert os.path.join("models", "e2e_isaac_ft_seed0.zip") in files
    assert T.sha16(H._model_copy()) == models[1]["sha16"] == doc["models"]["e2e_isaac_ft_seed0"]["sha16"]
    with pytest.raises(FileExistsError, match="never repeated"):
        H.fly("det", user_stop=True)
    _attempt(tmp_path, "a2", [0.93])                              # the record moves on: the flown model stays
    with pytest.raises(FileExistsError, match="ho_a1_ckpt_2_det.json exists; .*never repeated"):
        H.fly("det", user_stop=True)
    with pytest.raises(ValueError, match="one shot.*ho_a1_ckpt_2; ho_a2_ckpt_1 is refused"):
        H.check_flight({"row": {"attempt": "a2", "model": "ckpt_1"}, "model": {"sha16": "0" * 16}}, "det")
    assert _files(H.OUT) == files


def test_the_sampled_flight_and_the_score_keep_the_model_of_the_det_flight(tmp_path, monkeypatch, capsys):
    models = _attempt(tmp_path, "a1", [0.7])
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(_nine))
    monkeypatch.setattr(T, "evaluate", _fake_evaluate([]))
    H.fly("det", user_stop=True)
    _attempt(tmp_path, "a2", [0.75, 0.95])                        # rows appended after the det flight
    _not_validated(tmp_path, "a3", "running")
    with pytest.raises(ValueError, match='a1 ckpt_1 .*is below the target 0.90 .rule "user stop"'):
        H.fly("samp")                                             # the flag is still asked for
    H.main(["plan", "--user-stop"])
    out = capsys.readouterr().out
    assert "selection: ok: a1 ckpt_1" in out and "samp flight: ok: would fly ho_a1_ckpt_1_samp" in out
    doc = H.fly("samp", user_stop=True)
    assert doc["models"][H.MODEL_KEY]["sha16"] == models[0]["sha16"]
    assert doc["heldout"]["selection"] == I._read_json(H._doc_path("ho_a1_ckpt_1_det"))["heldout"]["selection"]
    assert doc["heldout"]["tuning_record"] == {"attempts": 2, "models": 3, "attempts_not_validated": ["a3"]}
    for mode in H.MODES:
        H.planar(mode)
        T.write_new(H.BASE_DOCS[mode], T.json_bytes(_base_doc(mode, (BASE, *H.CONTEXT),
                                                              dict.fromkeys((BASE, *H.CONTEXT), 5))))
    assert H.score()["run"] == "ho_a1_ckpt_1"


def test_a_partial_flight_resumes_its_own_model_after_the_record_has_grown(tmp_path, monkeypatch):
    _attempt(tmp_path, "a1", [0.7])
    flown = []
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(_nine, fail=(3, 7), flown=flown))
    with pytest.raises(RuntimeError, match="2 of 40 episodes failed"):
        H.fly("det", user_stop=True)
    assert len(flown) == 38 and not os.path.exists(H._doc_path("ho_a1_ckpt_1_det"))
    _attempt(tmp_path, "a2", [0.95])
    _not_validated(tmp_path, "a3", "running")
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(_nine, flown=flown))
    with pytest.raises(ValueError, match="det flight comes first"):
        H.fly("samp", user_stop=True)
    doc = H.fly("det", user_stop=True)
    assert flown[38:] == [3, 7] and (doc["episodes_flown"], doc["episodes_reused"]) == (2, 38)
    assert doc["heldout"]["selection"]["row"]["attempt"] == "a1"


def test_a_flight_that_failed_before_its_first_episode_still_keeps_other_models_out(tmp_path, monkeypatch):
    _attempt(tmp_path, "a1", [0.7])
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(_nine, fail=range(40)))
    with pytest.raises(RuntimeError, match="40 of 40 episodes failed"):
        H.fly("det", user_stop=True)
    _attempt(tmp_path, "a2", [0.95])
    with pytest.raises(ValueError, match="one shot.*ho_a1_ckpt_1; ho_a2_ckpt_1 is refused"):
        H.fly("det")


def test_a_missing_model_copy_is_never_replaced_by_a_changed_model(tmp_path, monkeypatch):
    models = _attempt(tmp_path, "a1", [0.7])
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(_nine))
    H.fly("det", user_stop=True)
    os.remove(H._model_copy())
    with open(models[0]["path"], "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError, match="is not the selected model"):
        H.fly("samp", user_stop=True)
    assert not os.path.exists(H._model_copy())


def test_a_model_copy_of_another_model_is_refused(tmp_path):
    _attempt(tmp_path, "a1", [0.92])
    os.makedirs(os.path.dirname(H._model_copy()))
    T.write_new(H._model_copy(), b"another model")
    with pytest.raises(ValueError, match="another model than ho_a1_ckpt_1"):
        H.fly("det")


def test_a_shifted_held_out_list_is_refused_before_any_flight(tmp_path, monkeypatch):
    _attempt(tmp_path, "a1", [0.92])
    monkeypatch.setattr(I, "select_storeys", lambda *a, **k: FAKE_40[::-1])
    D.held_out.cache_clear()
    with pytest.raises(ValueError, match=f"not the pre-registered test hash {D.TEST_SHA16}"):
        H.fly("det")
    lines, ok = H.plan()
    assert not ok and any(x.startswith("storey-draws: REFUSED") for x in lines)
    assert not os.path.exists(H.OUT)


def test_planar_refuses_a_changed_model_copy(tmp_path, monkeypatch):
    _attempt(tmp_path, "a1", [0.92])
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(_nine))
    H.fly("det")
    with open(H._model_copy(), "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError, match="is not the model of ho_a1_ckpt_1_det"):
        H.planar("det")
    assert not os.path.exists(H._doc_path("planar_det"))


def test_planar_and_score_wait_for_the_det_flight():
    for call in (lambda: H.planar("det"), H.score):
        with pytest.raises(ValueError, match="the det flight comes first"):
            call()


# ------------------------------------------------------------------------------------------------ plan
def test_plan_names_the_model_and_the_guards_and_writes_nothing(tmp_path, capsys):
    _attempt(tmp_path, "a1", [0.5, 0.7])
    (tmp_path / "tuning" / "a2_running").mkdir()
    before = _files(tmp_path)
    with pytest.raises(SystemExit, match="no flight is allowed"):
        H.main(["plan"])
    assert "selection: REFUSED" in capsys.readouterr().out
    H.main(["plan", "--user-stop"])
    out = capsys.readouterr().out
    assert 'a1 ckpt_2, det 0.700 on the validation storey-draws, rule "user stop"' in out
    assert "det flight: ok: would fly ho_a1_ckpt_2_det" in out and "samp flight: REFUSED" in out
    assert "1 attempts, 2 models; attempts not validated: a2_running" in out
    assert _files(tmp_path) == before


# ------------------------------------------------------------------------------------------------ documents and score
def _fly_all(tmp_path, monkeypatch, viewed):
    _attempt(tmp_path, "a1", [0.6, 0.7])
    calls = []
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(viewed))
    monkeypatch.setattr(T, "evaluate", _fake_evaluate(calls))
    for mode in H.MODES:
        H.main(["fly", "--mode", mode, "--user-stop"])
        H.main(["planar", "--mode", mode, "--workers", "2"])
    det = _base_doc("det", ("oracle", "greedy", "hybrid", BASE, "e2e_mask_ms"),
                    {"oracle": 10, "greedy": 8, "hybrid": 7, BASE: 5, "e2e_mask_ms": 1})
    samp = _base_doc("samp", ("hybrid", BASE), {"hybrid": 7, BASE: 6})
    samp["code_sha16"] = dict(samp["code_sha16"], **{"dr_nets.py": "old", "dr_env.py": "old"})   # flown before a move
    for mode, doc in (("det", det), ("samp", samp)):
        T.write_new(H.BASE_DOCS[mode], T.json_bytes(doc))
    return calls


def test_the_score_holds_the_success_rule_the_relative_rule_the_gain_and_the_context(tmp_path, monkeypatch):
    calls = _fly_all(tmp_path, monkeypatch, lambda mode, i: 9 if mode == "samp" or i % 4 else 8)
    assert [(c["det"], c["workers"], c["policies"]) for c in calls] == [(True, 2, [NAME]), (False, 2, [NAME])]
    assert T._same_dir(calls[0]["models_dir"], os.path.dirname(H._model_copy()))
    doc = H.score()
    s, det, samp = doc["success"], doc["modes"]["det"], doc["modes"]["samp"]
    assert s["det_coverage"] == pytest.approx(0.875) and s["passed"] is False and s["n_storey_draws"] == 40
    assert s["sampled_coverage"] == pytest.approx(0.9)            # the sampled mean never decides
    assert det["refused_total"] == 20 and det["refused_sensor_mismatch_total"] == 1
    rel = det["relative_rule"]
    assert rel["planar_cov"] == pytest.approx(0.8) and rel["passed"] is False and rel["gap"] < 0   # refused steps
    gain = {g["metric"]: g for g in det[f"gain_over_{BASE}"]}
    assert gain["coverage"]["n"] == 40 and gain["coverage"]["mean"] == pytest.approx(0.375)
    assert gain["coverage"]["lo"] < 0.375 < gain["coverage"]["hi"] and gain["path_m"]["mean"] == pytest.approx(10.0)
    assert samp[f"gain_over_{BASE}"][0]["mean"] == pytest.approx(0.3)
    assert [(p["storey"], p["n"]) for p in det["per_storey"]] == [(2, 10), (3, 10), (4, 10), (5, 10)]
    assert [p["coverage"] for p in det["per_storey"]] == pytest.approx([0.8, 0.9, 0.9, 0.9])
    assert doc["context"] == pytest.approx({"greedy": 0.8, "hybrid": 0.7, "oracle": 1.0})
    assert "e2e_mask_ms" not in {g["policy"] for g in det["groups"]} and det["baseline_same_code"] is True
    assert det["baseline_code_differs"] == [] and samp["baseline_same_code"] is False
    assert samp["baseline_code_differs"] == ["dr_env.py", "dr_nets.py"]
    assert {(c["a"], c["b"]) for c in samp["comparisons"]} == {(NAME, "hybrid")}
    with pytest.raises(FileExistsError, match="never overwritten"):
        H.score()
    with pytest.raises(FileExistsError, match="never overwritten"):
        H.planar("samp")


def test_every_document_records_the_tool_the_selection_and_the_record_size(tmp_path, monkeypatch):
    _fly_all(tmp_path, monkeypatch, _nine)
    _attempt(tmp_path, "a2", [0.1])                               # validated later: score reports the size at its time
    H.score()
    paths = [f for f in _files(H.OUT) if f.endswith(".json")]
    assert len(paths) == 80 + 5
    for name in paths:
        with open(os.path.join(H.OUT, name), "rb") as fh:
            raw = fh.read()
        assert b"\r" not in raw
        block = json.loads(raw)["heldout"]
        sel = block["selection"]
        assert block["tool_sha16"] == T.sha16(H.__file__) and block["protocol"].endswith("change5.md, amendment 2")
        assert sel["rule"] == "user stop" and sel["user_stop"] is True and sel["row"]["model"] == "ckpt_2"
        assert sel["model"]["sha16"] == sel["row"]["model_sha16"] == T.sha16(H._model_copy())
        want = (2, 3) if name == "score.json" else (1, 2)
        assert (block["tuning_record"]["attempts"], block["tuning_record"]["models"]) == want


def test_score_names_the_missing_documents_and_writes_nothing(tmp_path, monkeypatch):
    _attempt(tmp_path, "a1", [0.92])
    monkeypatch.setattr(I, "_nav_episode", _fake_episode(_nine))
    H.fly("det")
    with pytest.raises(ValueError, match="missing: .*planar_det.json"):
        H.score()
    assert not os.path.exists(H._doc_path("score"))


def test_score_refuses_a_flight_on_another_list_or_of_another_model(tmp_path, monkeypatch):
    _fly_all(tmp_path, monkeypatch, _nine)
    for mode, change, words in (
            ("det", lambda d: d["storeys"].reverse(), "its storey list has sha16"),
            ("samp", lambda d: d["storeys"].reverse(), "its storey list has sha16"),
            ("samp", lambda d: d["models"][H.MODEL_KEY].update(sha16="0" * 16), "flown with another model")):
        path = H._doc_path(f"ho_a1_ckpt_2_{mode}")
        with open(path, "rb") as fh:
            before = fh.read()
        doc = json.loads(before)
        change(doc)
        with open(path, "wb") as fh:
            fh.write(json.dumps(doc).encode())
        with pytest.raises(ValueError, match=f"ho_a1_ckpt_2_{mode}.json: {words}"):
            H.score()
        with open(path, "wb") as fh:
            fh.write(before)
    assert not os.path.exists(H._doc_path("score"))
    assert H.score()["success"]["passed"] is True                 # the unchanged documents are accepted


def test_success_at_exactly_the_target_and_just_below(tmp_path, monkeypatch):
    assert H.reached(0.90) and H.reached(float(np.mean([0.9] * 40))) and H.reached(1.0)
    assert not H.reached(0.90 - 1e-8) and not H.reached(None) and not H.reached(float("nan"))
    _fly_all(tmp_path, monkeypatch, _nine)
    s = H.score()["success"]
    assert s["passed"] is True and s["det_coverage"] == pytest.approx(0.9, abs=1e-12)


def test_one_column_below_the_target_fails(tmp_path, monkeypatch, capsys):
    _fly_all(tmp_path, monkeypatch, lambda mode, i: 8 if i == 0 else 9)
    H.main(["score"])
    assert 'ho_a1_ckpt_2 (rule "user stop"): FAIL, deterministic coverage 0.8975' in capsys.readouterr().out
    s = I._read_json(H._doc_path("score"))["success"]
    assert s["passed"] is False and s["det_coverage"] == pytest.approx(0.8975)


# ------------------------------------------------------------------------------------------------ merge
def _nav(viewed=9):
    doc = _base_doc("det", (BASE,), {BASE: viewed})
    return dict(doc, rows=[dict(r, policy=NAME) for r in doc["rows"]])


def test_merge_pairs_the_same_storey_draws_and_refuses_any_other():
    pols = (BASE, "greedy", "e2e_mask_ms")
    base = _base_doc("det", pols, dict.fromkeys(pols, 5))
    rows = H.merge_rows(_nav(), base)
    assert [r["policy"] for r in rows] == [NAME] * 40 + [BASE] * 40 + ["greedy"] * 40
    gain = H.S.paired(rows, NAME, BASE, "coverage", "isaac")
    assert gain["n"] == 40 and gain["mean"] == pytest.approx(0.4) and gain["a_better_share"] == 1.0

    def changed(i, **kw):
        return dict(base, rows=[dict(r, **kw) if k == i else r for k, r in enumerate(base["rows"])])
    for bad in (changed(4, fingerprint="other"), changed(4, key="other_s2"), changed(4, storey_seed=5),
                dict(base, rows=base["rows"][1:]), dict(base, rows=base["rows"] + base["rows"][:1])):
        with pytest.raises(ValueError, match="did not fly the same storey-draws"):
            H.merge_rows(_nav(), bad)
    with pytest.raises(ValueError, match="different evaluation modes"):
        H.merge_rows(_nav(), dict(base, deterministic=False))
    with pytest.raises(ValueError, match=f"no rows of {BASE}"):
        H.merge_rows(_nav(), dict(base, rows=base["rows"][40:]))
    with pytest.raises(ValueError, match=f"rows of {NAME} only"):
        H.merge_rows(base, base)


# ------------------------------------------------------------------------------------------------ strategy 5
NR = "e2e_mask_mem_nr"


def test_an_nr_attempt_flies_with_its_own_settings_in_both_modes(tmp_path, monkeypatch, capsys):
    """An attempt of the profile e2e_mask_mem_nr (trained, or evaluation-only from dr_isaac_reprofile) is flown with the
    profile's heading-flag rules, in both modes and in the planar evaluation."""
    assert H.PROFILES == (BASE, MEM, NR)
    monkeypatch.setitem(P.E2E_ENV, NAME, dict(P.E2E_ENV[NAME]))
    _attempt(tmp_path, "a5", [0.92], obs=NR)
    seen, fake = [], _fake_episode(_nine)

    def episode(state, task):
        seen.append(P.E2E_ENV[NAME] == P.E2E_ENV[NR] and P.E2E_ENV[NAME]["no_reverse"] == 8)
        return fake(state, task)

    def evaluate(*a, **k):
        seen.append(P.E2E_ENV[NAME] == P.E2E_ENV[NR])
        return _fake_evaluate([])(*a, **k)
    monkeypatch.setattr(I, "_nav_episode", episode)
    monkeypatch.setattr(T, "evaluate", evaluate)
    assert H.select()["obs"] == NR
    H.main(["plan"])
    assert f"observation profile {NR}" in capsys.readouterr().out
    docs = [H.fly("det"), H.fly("samp"), H.planar("det"), H.planar("samp")]
    assert all(d["heldout"]["selection"]["obs"] == NR for d in docs)
    assert len(seen) == 82 and all(seen) and P.E2E_ENV[NAME] == P.E2E_ENV[BASE]
    H.register(NR)
    assert P.E2E_ENV[NAME] == P.E2E_ENV[NR] and P.E2E_ENV[NAME] is not P.E2E_ENV[NR]


# ------------------------------------------------------------------------------------------------ s5 review fix
RULING = "user, 22 Dec 2026: the models of a3_mem flown with e2e_mask_mem_nr count for the stop rule"


def _evaluation_only(tmp_path, attempt, covs, ruling=None):
    """An evaluation-only attempt of dr_isaac_reprofile (models of a3_mem flown with e2e_mask_mem_nr) and its rows."""
    models = _attempt(tmp_path, attempt, covs, obs=NR, evaluation_only=True, user_ruling=ruling)
    cfg = {"id": attempt, "obs": NR, "evaluation_only": True, "source_attempt": "a3_mem", "user_ruling": ruling}
    (tmp_path / "tuning" / attempt / "config.json").write_bytes(json.dumps(cfg).encode())
    return models


def test_an_evaluation_only_attempt_is_validated_but_never_selected_without_the_users_ruling(tmp_path, monkeypatch):
    """s5/FIX.md: its models count as validated (they do not block a user stop), but a row of it at 0.93 neither stops
    the tuning nor becomes the selection, and the guard refuses it even if a selection named it."""
    _attempt(tmp_path, "a3_mem", [0.82], obs=MEM)
    _evaluation_only(tmp_path, "a3nr", [0.93])
    assert H.unvalidated() == []
    with pytest.raises(ValueError, match="below the target"):
        H.select()
    sel = H.select(user_stop=True)
    assert (sel["row"]["attempt"], sel["obs"]) == ("a3_mem", MEM)
    row = next(r for r in TU.read_record() if r["attempt"] == "a3nr")
    monkeypatch.setattr(TU, "select_model", lambda rows: {"rule": H.AT_TARGET, "row": row})
    with pytest.raises(ValueError, match="evaluation-only attempt .* without the user's ruling"):
        H.select()


def test_an_evaluation_only_attempt_with_the_users_ruling_is_selected_like_any_other(tmp_path):
    _attempt(tmp_path, "a3_mem", [0.82], obs=MEM)
    _evaluation_only(tmp_path, "a3nr", [0.93], ruling=RULING)
    sel = H.select()
    assert (sel["rule"], sel["row"]["attempt"], sel["obs"]) == (H.AT_TARGET, "a3nr", NR)
