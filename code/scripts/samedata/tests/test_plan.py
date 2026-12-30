"""Plan Task 1: the shared frame plan of the three simulators (scripts/samedata/plan.py, format samedata-plan/1).

The plans here are built from the base dataset gercekci-v2 (through frame_ref.select_draws) and M4's tours (through
traj_read); files are written only into pytest's tmp_path, to which the tests point plan.PLANS_DIR.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import re
import sys

import pytest

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.insert(0, _SAMEDATA)

import plan as PL  # noqa: E402  (it puts scripts/isaac on sys.path)
import frame_ref  # noqa: E402
import paths  # noqa: E402
import traj_read  # noqa: E402

DATASET = "gercekci-v2"
KEYS = ["c029_f0016", "c000_f0001"]            # a walk frame on storey 4 and a target frame on storey 3
TOURS = [("drone_browser", [0, 3]), ("robot_browser", [2])]


@functools.lru_cache(maxsize=1)
def _built() -> dict:
    return PL.build_plan("t1", DATASET, KEYS, TOURS)


def built() -> dict:
    """A deep copy of the plan t1 (built once per session: the dataset walk takes about 10 s)."""
    return copy.deepcopy(_built())


@functools.lru_cache(maxsize=1)
def m3_records() -> dict:
    """{key: record} of M3's frame list of gercekci-v2, records that frame_ref.select_draws gave M3."""
    content = paths.read_json(paths.frames_json(DATASET))
    return {r["key"]: r for r in content["frames"]}


def test_dataset_frames_keep_pose_draw_and_exposure():
    p = built()
    assert p["format"] == PL.FORMAT == "samedata-plan/1"
    assert (p["name"], p["dataset"], p["scene_id"]) == ("t1", DATASET, paths.SCENE_ID)
    assert list(p) == ["format", "name", "scene_id", "dataset", "config_sha256", "draws", "frames"]
    frames = {f["key"]: f for f in p["frames"]}
    for key in KEYS:
        rec, f = m3_records()[key], frames[key]
        assert (f["source"], f["kind"]) == ("dataset", rec["mode"])
        assert f["pose"] == rec["pose"] and list(f["pose"]) == list(PL.POSE_KEYS)    # every number exactly
        assert f["exposure"] == rec["exposure"]
        draw = p["draws"][f["draw"]]
        assert draw["key"] == rec["draw"]
        assert draw["scene_draw"] == rec["scene_draw"]
        assert draw["storeys"] == rec["storeys"]
    assert frames["c029_f0016"]["camera_storey"] == 4 and frames["c000_f0001"]["camera_storey"] == 3
    assert [f["key"] for f in p["frames"]][:2] == sorted(KEYS)
    assert [d["key"] for d in p["draws"]] == sorted({d["key"] for d in p["draws"]})
    config = frame_ref.confirm_base_dataset(os.path.join(paths.DATASETS_DIR, DATASET))
    assert p["config_sha256"] == hashlib.sha256(paths.json_bytes(config)).hexdigest()


def test_tour_samples_use_their_tours_draw(monkeypatch):
    p = built()
    frames = {f["key"]: f for f in p["frames"]}
    for stem, indices in TOURS:
        content = traj_read.read(stem)
        meta, samples = content["meta"], traj_read.camera_samples(content)
        for i in indices:
            f = frames[f"{stem}-{i:04d}"]
            assert (f["source"], f["kind"]) == ("tour", meta["vehicle"])
            draw = p["draws"][f["draw"]]
            assert draw["key"] == meta["draw"] and draw["scene_draw"] == meta["scene_draw"]
            assert f["pose"] == samples[i]["pose"]
            assert f["exposure"] == PL.TOUR_EXPOSURE == 0.9
            if meta["vehicle"] == "drone":
                assert f["camera_storey"] is None and f["pose"]["h"] is None
            else:
                assert f["camera_storey"] == meta["storey"] and f["pose"]["h"] is not None
    real = PL.traj_read.read

    def other_dataset(stem):
        content = real(stem)
        return {**content, "meta": {**content["meta"], "dataset": "another-dataset"}}

    monkeypatch.setattr(PL.traj_read, "read", other_dataset)
    with pytest.raises(ValueError, match="another-dataset"):
        PL.build_plan("t2", DATASET, [], [("drone_browser", [0])])
    monkeypatch.setattr(PL.traj_read, "read", real)
    with pytest.raises(ValueError, match="sample"):
        PL.build_plan("t2", DATASET, [], [("drone_browser", [10 ** 6])])
    with pytest.raises(ValueError, match="twice"):
        PL.build_plan("t2", DATASET, ["c000_f0001", "c000_f0001"], [])


def test_camera_storey_needs_one_floor_within_1_mm():
    tops = [0.0, 0.6, 3.6, 6.6]
    pose = {"x": 1.0, "y": 2.0, "z": 8.0, "h": 1.4, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
    assert PL.camera_storey(pose, tops) == 3
    assert PL.camera_storey({**pose, "z": 8.0009}, tops) == 3
    assert PL.camera_storey({**pose, "h": None, "z": 20.0}, tops) is None
    with pytest.raises(ValueError, match="1 mm"):
        PL.camera_storey({**pose, "z": 8.0011}, tops)


def test_plan_is_written_once(tmp_path, monkeypatch):
    folder = tmp_path / "plans"
    monkeypatch.setattr(PL, "PLANS_DIR", str(folder))
    p = built()
    path = PL.write_plan(p)
    assert path == os.path.join(str(folder), "t1.json")
    data = open(path, "rb").read()
    assert data == PL.plan_bytes(p) and b"\r" not in data and data.endswith(b"\n")
    assert open(path + ".sha256", "rb").read() == (hashlib.sha256(data).hexdigest() + "\n").encode("ascii")
    with pytest.raises(FileExistsError):
        PL.write_plan(p)
    assert open(path, "rb").read() == data
    q = built()
    q["name"] = "t3"
    (folder / "t3.json.sha256").write_bytes(b"0" * 64 + b"\n")
    with pytest.raises(FileExistsError):
        PL.write_plan(q)
    assert not (folder / "t3.json").exists()


def _write_pair(folder, name: str, data: bytes, digest: str | None = None) -> str:
    path = folder / f"{name}.json"
    path.write_bytes(data)
    (folder / f"{name}.json.sha256").write_bytes(((digest or hashlib.sha256(data).hexdigest()) + "\n").encode())
    return str(path)


def test_read_plan_checks_sha256(tmp_path, monkeypatch):
    plans = tmp_path / "plans"                           # read_plan reads plan files in PLANS_DIR only
    monkeypatch.setattr(PL, "PLANS_DIR", str(plans))
    p = built()
    path = PL.write_plan(p)
    assert PL.read_plan("t1") == p and PL.read_plan(path) == p
    data = open(path, "rb").read()
    tampered = _write_pair(plans, "tampered", data.replace(b'"name": "t1"', b'"name": "t9"', 1),
                           hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match="sha256"):
        PL.read_plan(tampered)
    lone = plans / "lone.json"
    lone.write_bytes(data)
    with pytest.raises(FileNotFoundError):
        PL.read_plan(str(lone))
    q = copy.deepcopy(p)
    q["format"] = "samedata-plan/2"
    with pytest.raises(ValueError, match="format"):
        PL.read_plan(_write_pair(plans, "format2", (json.dumps(q, indent=1) + "\n").encode()))
    loose = json.dumps(p).encode()                       # the right content, not in plan_bytes' form
    with pytest.raises(ValueError, match="form"):
        PL.read_plan(_write_pair(plans, "loose", loose))


def test_read_plan_refuses_a_plan_outside_plans_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, "PLANS_DIR", str(tmp_path / "plans"))
    p = built()
    inside = PL.write_plan(p)
    outside = _write_pair(tmp_path, "t1", PL.plan_bytes(p))          # the same valid plan, beside PLANS_DIR
    assert PL.read_plan("t1") == p and PL.read_plan(inside) == p     # a plan in PLANS_DIR still reads

    def no_open(*args, **kwargs):
        raise AssertionError(f"read_plan opened {args[0]!r} before checking the path")

    monkeypatch.setattr(PL, "open", no_open, raising=False)
    with pytest.raises(PermissionError, match=re.escape(outside)):
        PL.read_plan(outside)


def test_read_plan_refuses_a_path_in_a_refused_place(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, "PLANS_DIR", str(tmp_path))
    (tmp_path / "replay").mkdir()
    path = str(tmp_path / "replay" / "x.json")           # no such file: opening it would raise FileNotFoundError
    with pytest.raises(PermissionError, match=re.escape(path)):
        PL.read_plan(path)


def test_check_plan_refuses_bad_rows():
    p = built()
    PL.check_plan(p)
    drone = next(f["key"] for f in p["frames"] if f["kind"] == "drone")
    walk = next(f["key"] for f in p["frames"] if f["kind"] == "walk")
    changes = [
        (drone, lambda q, f: f["pose"].update(h=1.5)),                    # h set on a row without a storey
        (walk, lambda q, f: f.update(camera_storey=None)),                # a walk row without its storey
        (walk, lambda q, f: f.update(camera_storey=2)),                   # z - h is not storey 2's floor top
        (walk, lambda q, f: f["pose"].update(z=f["pose"]["z"] + 0.002)),  # 2 mm off the floor top + h
        (walk, lambda q, f: f.update(draw=len(q["draws"]))),              # a draw index past the draws
        (walk, lambda q, f: f.update(exposure=0.0)),
        (walk, lambda q, f: f.update(source="replay")),
        (walk, lambda q, f: f.update(kind="robot")),                      # a dataset row of a tour's kind
        (drone, lambda q, f: q["frames"].append(copy.deepcopy(f))),       # a key twice
        (walk, lambda q, f: q.update(scene_id="c105edc105edc105")),
        (walk, lambda q, f: q.update(extra=1)),
        (walk, lambda q, f: q["draws"].append({**copy.deepcopy(q["draws"][0]), "key": "c999_d99"})),  # unused
    ]
    for key, change in changes:
        q = copy.deepcopy(p)
        change(q, next(r for r in q["frames"] if r["key"] == key))
        assert q != p
        with pytest.raises(ValueError):
            PL.check_plan(q)
