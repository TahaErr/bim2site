"""The reference frame lists (frame_ref): M1's all-concrete frames (M1 Task 7) and M2's scene draws (M2 Task 5)."""
import collections
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

import numpy as np
import pytest

import frame_ref as F
import paths as P
from conftest import IMAGES, POSE, make_dataset, meta, meta_sha, needs_dataset

CONCRETE = ["concrete"] * 6
NOT_CONCRETE = ["formwork_cast"] * 6


def test_replay_dataset_refused_before_any_frame_is_read(tmp_path):
    # make_dataset(folder, config, frames) in conftest.py: writes config.json and, per "cNNN/fNNNN", a meta.json (a
    # dict, a raw string, or None for no file) with empty image files; meta(...) builds a base-frame meta.json (scene
    # SCENE_ID, six storey records, camera pose and INTRINSICS, instances, files with the sha256 of the empty image
    # files); meta_sha(name) is that sha256
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID, "replay": {"x": 1}}, frames={"c000/f0000": "not json"})
    with pytest.raises(PermissionError):                # a JSONDecodeError here would mean a frame was read
        F.select_frames(str(ds))

def test_scene_checked(tmp_path):
    with pytest.raises(PermissionError):
        F.confirm_base_dataset(str(make_dataset(tmp_path / "a", {"scene": P.TWIN_SCENE_ID}, frames={})))
    with pytest.raises(ValueError):
        F.confirm_base_dataset(str(make_dataset(tmp_path / "b", {"scene": "0710bd4ae6b3a477"}, frames={})))

def test_all_concrete_selection(tmp_path):
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID}, frames={
        "c000/f0003": meta(states=["concrete"] * 6, clutter=[120], mode="walk"),
        "c001/f0000": meta(states=["concrete"] * 5 + ["formwork"]),
        "c000/f0004": None})                            # folder without meta.json
    recs = F.select_frames(str(ds))
    assert [r["key"] for r in recs] == ["c000_f0003"] and recs[0]["mode"] == "walk" and recs[0]["clutter_pixels"] == 120
    assert recs[0]["files"]["sem.png"][1] == meta_sha("sem.png")

def test_intrinsics_checked(tmp_path):
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID}, frames={"c000/f0000": meta(states=["concrete"] * 6, fx=900.0)})
    with pytest.raises(ValueError):
        F.select_frames(str(ds))

@needs_dataset("gercekci-v2")
def test_real_gercekci_v2():
    recs = F.select_frames(os.path.join(P.DATASETS_DIR, "gercekci-v2"))
    assert len(recs) == 50 and {r["combo"] for r in recs} == {0}
    assert collections.Counter(r["mode"] for r in recs) == {"target": 30, "walk": 15, "drone": 5}
    assert sum(r["clutter_pixels"] == 0 for r in recs) == 12

def test_runs_as_a_script():
    r = subprocess.run([sys.executable, "-B", os.path.join(P.PROJECT, "scripts", "isaac", "frame_ref.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# Beyond the brief's list: all_concrete's rule, a record's full content (Tasks 11 and 12 read it), the walk's order
# and folder names, the checks on every frame, CONFIRMED, the read guard, and main's write, skip and stop rules.

def test_all_concrete_rule():
    assert F.all_concrete(meta(states=CONCRETE))
    for states in (CONCRETE[:5], CONCRETE + ["concrete"], CONCRETE[:5] + ["empty"], ["stripping"] + CONCRETE[:5]):
        assert not F.all_concrete(meta(states=states)), states
    assert not F.all_concrete({}) and not F.all_concrete({"storeys": None})

def test_record_holds_the_frame_values(tmp_path):
    m = meta(states=CONCRETE, clutter=[120, 30], props=[7], elements=[5000, 700], mode="drone")
    m["files"] = {name: hashlib.sha256(name.encode()).hexdigest() for name in IMAGES}      # one value per file
    ds = make_dataset(tmp_path / "ds-a", {"scene": P.SCENE_ID}, frames={"c002/f0017": m})
    folder = os.path.join(ds, "frames", "c002", "f0017")
    assert F.select_frames(ds) == [{
        "dataset": "ds-a", "combo": 2, "frame": 17, "key": "c002_f0017", "mode": "drone", "pose": POSE,
        "files": {name: [os.path.join(folder, name), m["files"][name]] for name in IMAGES},
        "clutter_pixels": 157, "element_pixels": 5700}]                             # props count as clutter

def test_walk_is_sorted_and_takes_finished_frame_folders_only(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID}, frames={
        "c001/f0000": meta(states=CONCRETE), "c000/f0010": meta(states=CONCRETE), "c000/f0002": meta(states=CONCRETE),
        "c000/f0003.k2j3l4m5.tmp": meta(states=CONCRETE),      # a frame being written (CONTRACT.md)
        "c000.old/f0000": meta(states=CONCRETE), "c000/g0001": meta(states=CONCRETE)})
    with open(os.path.join(ds, "frames", "c002"), "wb"):      # a file, not a combination folder
        pass
    listdir = os.listdir                                # NTFS lists names in sorted order: list them in reverse
    monkeypatch.setattr(os, "listdir", lambda path: sorted(listdir(path), reverse=True))
    assert [r["key"] for r in F.select_frames(ds)] == ["c000_f0002", "c000_f0010", "c001_f0000"]

@pytest.mark.parametrize("bad, error", [
    (dict(meta(states=NOT_CONCRETE), replay={"table": "t"}), PermissionError),
    (dict(meta(states=NOT_CONCRETE), scene=P.TWIN_SCENE_ID), PermissionError),
    (dict(meta(states=NOT_CONCRETE), scene="0710bd4ae6b3a477"), ValueError),
    (meta(states=NOT_CONCRETE, fx=900.0), ValueError),
    ("not json", ValueError),
    ({k: v for k, v in meta(states=CONCRETE).items() if k != "files"}, ValueError)],    # kept, but no "files"
    ids=["replay", "twin", "other_scene", "intrinsics", "not_json", "kept_without_files"])
def test_every_frame_is_checked(tmp_path, bad, error):
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID}, frames={"c000/f0000": meta(states=CONCRETE), "c005/f0001": bad})
    with pytest.raises(error) as refusal:               # a frame that is not kept is checked all the same
        F.select_frames(ds)
    assert os.path.join(ds, "frames", "c005", "f0001", "meta.json") in str(refusal.value)

def test_only_a_base_dataset_is_confirmed(tmp_path):
    ds = make_dataset(tmp_path / "base", {"scene": P.SCENE_ID, "seed": 1}, frames={})
    assert F.confirm_base_dataset(ds) == {"scene": P.SCENE_ID, "seed": 1} and P.CONFIRMED == {ds}
    refused = [({"scene": P.SCENE_ID, "replay": {}}, PermissionError), ({"scene": P.TWIN_SCENE_ID}, PermissionError),
               ({"scene": P.SCENE_ID.upper()}, ValueError), ({}, ValueError), (["scene", P.SCENE_ID], ValueError)]
    for i, (config, error) in enumerate(refused):      # an empty "replay" value counts: the key decides
        with pytest.raises(error):
            F.confirm_base_dataset(make_dataset(tmp_path / f"refused{i}", config, frames={}))
    assert P.CONFIRMED == {ds}

def test_every_read_passes_the_read_guard(tmp_path, monkeypatch):
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID}, frames={
        "c000/f0000": meta(states=CONCRETE), "c001/f0002": meta(states=NOT_CONCRETE), "c001/f0003": None})
    guard, seen = P.check_allowed, []
    monkeypatch.setattr(P, "check_allowed", lambda path: seen.append(os.path.relpath(path, ds)) or guard(path))
    F.select_frames(ds)
    expected = ["config.json", "frames", os.path.join("frames", "c000"), os.path.join("frames", "c001"),
                os.path.join("frames", "c000", "f0000", "meta.json"),
                os.path.join("frames", "c001", "f0002", "meta.json")]
    assert sorted(seen) == sorted(expected)             # each once; no image file and nothing else


def main_dataset(tmp_path, monkeypatch):
    """Point paths.DATASETS_DIR and paths.OUT_DIR at tmp_path / "datasets" and tmp_path / "isaac", so that main never
    touches the real places here, and write the dataset "ds" there: c000/f0000 (walk) and c000/f0001 (target, clutter
    in view) all concrete, c001/f0000 not. Returns the path of its frames.json."""
    monkeypatch.setattr(P, "DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "isaac"))
    make_dataset(tmp_path / "datasets" / "ds", {"scene": P.SCENE_ID}, frames={
        "c000/f0000": meta(states=CONCRETE, mode="walk"), "c000/f0001": meta(states=CONCRETE, clutter=[40]),
        "c001/f0000": meta(states=CONCRETE[:5] + ["empty"])})
    return tmp_path / "isaac" / "m1" / "ds" / "frames.json"

def test_main_writes_the_list_and_then_leaves_it(tmp_path, monkeypatch, capsys):
    out = main_dataset(tmp_path, monkeypatch)
    F.main(["--dataset", "ds"])
    summary = "ds: 2 frames (target 1, walk 1, drone 0), 1 without clutter in view"
    assert capsys.readouterr().out == summary + "\n"
    config = tmp_path / "datasets" / "ds" / "config.json"
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "dataset": "ds", "scene": P.SCENE_ID, "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "frames": F.select_frames(str(tmp_path / "datasets" / "ds"))}
    log = (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8")
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d [^\n]*\n", log) and summary in log and str(out) in log
    before = out.read_bytes()
    F.main(["--dataset", "ds"])                         # the same list: left as it is, and nothing is logged
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and lines[0] == summary and lines[1].endswith("left as it is")
    assert out.read_bytes() == before and (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8") == log

@pytest.mark.parametrize("change", ["frame", "config"])
def test_main_stops_on_another_list(tmp_path, monkeypatch, change):
    out = main_dataset(tmp_path, monkeypatch)
    F.main(["--dataset", "ds"])
    before, log = out.read_bytes(), (tmp_path / "isaac" / "LOG.md").read_bytes()
    ds = tmp_path / "datasets" / "ds"
    if change == "frame":                               # c000/f0000 rendered again, as a drone frame
        (ds / "frames" / "c000" / "f0000" / "meta.json").write_text(json.dumps(meta(states=CONCRETE, mode="drone")),
                                                                    encoding="utf-8")
    else:                                               # the same frames under another config.json
        (ds / "config.json").write_text(json.dumps({"scene": P.SCENE_ID, "seed": 2}), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        F.main(["--dataset", "ds"])
    assert str(stop.value).endswith(f"rename {out.parent} to {out.parent}.<YYYYmmdd-HHMM> first")
    assert out.read_bytes() == before and (tmp_path / "isaac" / "LOG.md").read_bytes() == log

def test_main_never_overwrites_a_list_that_appears_after_its_check(tmp_path, monkeypatch):
    out = main_dataset(tmp_path, monkeypatch)
    F.main(["--dataset", "ds"])
    before, log = out.read_bytes(), (tmp_path / "isaac" / "LOG.md").read_bytes()
    (tmp_path / "datasets" / "ds" / "config.json").write_text(json.dumps({"scene": P.SCENE_ID, "seed": 2}),
                                                              encoding="utf-8")
    exists = os.path.exists                             # frames.json is missing at the check, as if written meanwhile
    monkeypatch.setattr(os.path, "exists", lambda path: path != str(out) and exists(path))
    with pytest.raises(FileExistsError):
        F.main(["--dataset", "ds"])
    assert out.read_bytes() == before and (tmp_path / "isaac" / "LOG.md").read_bytes() == log

def test_main_writes_nothing_without_frames_or_for_a_path(tmp_path, monkeypatch):
    main_dataset(tmp_path, monkeypatch)
    make_dataset(tmp_path / "datasets" / "none", {"scene": P.SCENE_ID},
                 frames={"c000/f0000": meta(states=NOT_CONCRETE)})
    with pytest.raises(SystemExit) as stop:
        F.main(["--dataset", "none"])
    assert str(stop.value) == "none: no all-concrete frame; nothing written"
    for name in ("..", "../ds", os.path.join("ds", "frames")):
        with pytest.raises(SystemExit) as stop:         # argparse refuses a path as the name: exit status 2
            F.main(["--dataset", name])
        assert stop.value.code == 2
    assert not os.path.exists(tmp_path / "isaac")


# M2 Task 5: M2's list of whole scene draws (draw_key, select_draws) and main's --milestone.

MARK = "NAME-MARK"                                      # in the synthetic storey names
FRONT = {"share": 0.4, "frontDir": 1.5, "halfShare": 0.15, "frontSeed": 9}
CHOSEN = {"c052_f0048": "target", "c062_f0009": "target", "c073_f0049": "target", "c072_f0027": "target",
          "c054_f0007": "target", "c029_f0015": "walk", "c070_f0026": "walk", "c067_f0034": "walk",
          "c073_f0047": "walk", "c072_f0039": "walk", "c052_f0013": "drone", "c039_f0021": "drone",
          "c058_f0019": "drone", "c073_f0019": "drone", "c003_f0029": "drone"}     # the 15 chosen frames, their modes
M2_KEYS = [f"c000_d{d:02d}" for d in range(10)] + [
    "c003_d05", "c029_d03", "c039_d04", "c052_d02", "c052_d09", "c054_d01", "c058_d03", "c062_d01", "c067_d06",
    "c070_d05", "c072_d05", "c072_d07", "c073_d03", "c073_d09"]


def frames_of(combo, numbers, states=NOT_CONCRETE, **fields) -> dict:
    """make_dataset's frames {"cNNN/fNNNN": meta(...)} for the frame numbers of the combination combo, each meta.json
    with its own combo and frame (and so the draw frame // 5) and the other meta() fields given."""
    return {f"c{combo:03d}/f{n:04d}": meta(states, combo=combo, frame=n, **fields) for n in numbers}


def has_key(value, key) -> bool:
    """Whether value, or a dict or list nested in it, is a dict with the key."""
    if isinstance(value, dict):
        return key in value or any(has_key(v, key) for v in value.values())
    return isinstance(value, list) and any(has_key(v, key) for v in value)


def test_select_draws_takes_whole_draws(tmp_path):
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID}, frames={**frames_of(1, range(13)), **frames_of(0, range(10))})
    recs = F.select_draws(ds, ["c001_d01"])
    assert [r["key"] for r in recs] == ["c001_f0005", "c001_f0006", "c001_f0007", "c001_f0008", "c001_f0009"]
    assert [r["draw"] for r in recs] == ["c001_d01"] * 5
    recs = F.select_draws(ds, ("c001_d02", "c000_d01"))     # in the walk's order; c001_d02 holds f0010 to f0012 only
    assert [r["key"] for r in recs] == ["c000_f0005", "c000_f0006", "c000_f0007", "c000_f0008", "c000_f0009",
                                        "c001_f0010", "c001_f0011", "c001_f0012"]

def test_m2_record_fields(tmp_path):
    # M1's record with clutter_pixels counting kind clutter only, then the draw, the props' pixels, the exposure, the
    # storey records without their names and the draw's settings; no key "name" anywhere, and no storey name
    m = meta(["stripping", "formwork_deck"], clutter=[120, 30], props=[7, 5], mode="drone", mixed=[FRONT],
             names=[f"{MARK} {k}" for k in range(2)], combo=2, frame=17, exposure=0.8125)
    m["camera"].update(storey=1, storey_name=f"{MARK} 1")
    m["storeys"][0]["unlisted"] = 1                     # fields beyond the record's are not copied
    m["scene_draw"]["unlisted"] = 1
    ds = make_dataset(tmp_path / "ds-a", {"scene": P.SCENE_ID}, frames={"c002/f0017": m})
    folder = os.path.join(ds, "frames", "c002", "f0017")
    recs = F.select_draws(ds, ["c002_d03"])
    assert recs == [{
        "dataset": "ds-a", "combo": 2, "frame": 17, "key": "c002_f0017", "mode": "drone", "pose": POSE,
        "files": {name: [os.path.join(folder, name), meta_sha(name)] for name in IMAGES},
        "clutter_pixels": 150, "element_pixels": 5700, "draw": "c002_d03", "prop_pixels": 12, "exposure": 0.8125,
        "storeys": [{"index": 0, "state": "stripping", "slab_above": True, "floor": True, "mixed": FRONT},
                    {"index": 1, "state": "formwork_deck", "slab_above": False, "floor": True, "mixed": None}],
        "scene_draw": {"seeds": {"geometry": 20261129, "plywood": 1, "clutter": 2}, "sun_elevation": 45.0,
                       "sun_azimuth": 120.0, "clutter_density": 1.5, "requested": ["stripping", "formwork_deck"],
                       "mixed": [FRONT, None]}}]
    assert not has_key(recs, "name") and MARK not in json.dumps(recs)

def test_m1_output_unchanged(tmp_path, monkeypatch, capsys):
    # --milestone m1, the default, writes M1's bytes (M1's fields in M1's order, props counted as clutter, no M2
    # field), M1's summary and M1's LOG line
    monkeypatch.setattr(P, "DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "isaac"))
    ds = make_dataset(tmp_path / "datasets" / "ds", {"scene": P.SCENE_ID, "seed": 1}, frames={
        "c000/f0000": meta(CONCRETE, clutter=[40], props=[7], exposure=0.8),
        "c000/f0001": meta(CONCRETE, mode="walk", frame=1), "c001/f0000": meta(NOT_CONCRETE, combo=1)})
    F.main(["--dataset", "ds", "--milestone", "m1"])
    out = tmp_path / "isaac" / "m1" / "ds" / "frames.json"
    config_sha = hashlib.sha256((tmp_path / "datasets" / "ds" / "config.json").read_bytes()).hexdigest()

    def record(n, mode, clutter):
        folder = os.path.join(ds, "frames", "c000", f"f{n:04d}")
        return {"dataset": "ds", "combo": 0, "frame": n, "key": f"c000_f{n:04d}", "mode": mode, "pose": POSE,
                "files": {name: [os.path.join(folder, name), meta_sha(name)] for name in IMAGES},
                "clutter_pixels": clutter, "element_pixels": 5700}

    m1 = {"dataset": "ds", "scene": P.SCENE_ID, "config_sha256": config_sha,
          "frames": [record(0, "target", 47), record(1, "walk", 0)]}
    assert out.read_bytes() == (json.dumps(m1, indent=1) + "\n").encode("utf-8")     # as M1's writer wrote it
    summary = "ds: 2 frames (target 1, walk 1, drone 0), 1 without clutter in view"
    assert capsys.readouterr().out == summary + "\n"
    line = f"Reference frame list (frame_ref.py): {summary}. Record: {out} (config.json sha256 {config_sha[:16]})."
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d " + re.escape(line) + "\n",
                        (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8"))
    F.main(["--dataset", "ds"])                         # without --milestone: the same bytes, left as they are
    assert capsys.readouterr().out.splitlines()[1].endswith("left as it is")
    assert not (tmp_path / "isaac" / "m2").exists()


def m2_places(tmp_path, monkeypatch, frames):
    """Point paths.DATASETS_DIR and paths.OUT_DIR at tmp_path / "datasets" and tmp_path / "isaac" and M2_DRAWS at
    c000_d00 and c001_d01, and write the dataset "ds" there with frames. Returns the path of its M2 frames.json."""
    monkeypatch.setattr(P, "DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "isaac"))
    monkeypatch.setattr(F, "M2_DRAWS", ("c000_d00", "c001_d01"))
    make_dataset(tmp_path / "datasets" / "ds", {"scene": P.SCENE_ID}, frames)
    return tmp_path / "isaac" / "m2" / "ds" / "frames.json"

def test_m2_rename_text(tmp_path, monkeypatch):
    out = m2_places(tmp_path, monkeypatch, {**frames_of(0, range(5)), **frames_of(1, range(5, 10))})
    F.main(["--dataset", "ds", "--milestone", "m2"])
    before, log = out.read_bytes(), (tmp_path / "isaac" / "LOG.md").read_bytes()
    (tmp_path / "datasets" / "ds" / "frames" / "c001" / "f0007" / "meta.json").write_text(    # rendered again
        json.dumps(meta(NOT_CONCRETE, combo=1, frame=7, exposure=1.05)), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        F.main(["--dataset", "ds", "--milestone", "m2"])
    text = str(stop.value)
    assert text.startswith(f"{out} holds another list; rename {out} to {out}.<YYYYmmdd-HHMM> first")  # the file
    report = str(out.parent / "report")
    for made in ("D:/isaac/out/m2/stages/ds", "D:/isaac/out/m2/raw/ds", "D:/isaac/out/m2/encoded/ds", report):
        assert made in text
    assert out.read_bytes() == before and (tmp_path / "isaac" / "LOG.md").read_bytes() == log

@needs_dataset("gercekci-v2")
def test_real_m2_list():
    recs = F.select_draws(os.path.join(P.DATASETS_DIR, "gercekci-v2"), F.M2_DRAWS)
    draws = collections.Counter(r["draw"] for r in recs)
    assert len(recs) == 120 and sorted(draws) == M2_KEYS and set(draws.values()) == {5}
    assert {r["key"]: r["mode"] for r in recs if r["key"] in CHOSEN} == CHOSEN
    assert all(r["draw"] == f"c{r['combo']:03d}_d{r['frame'] // 5:02d}" for r in recs)
    m1 = P.read_json(os.path.join(P.OUT_DIR, "m1", "gercekci-v2", "frames.json"))["frames"]
    c000 = [r for r in recs if r["combo"] == 0]
    assert [r["key"] for r in c000] == [r["key"] for r in m1]
    assert [{key: r[key] for key in old} for r, old in zip(c000, m1)] == m1     # c000 has no prop: M1's fields equal
    assert not has_key(recs, "name")


# Beyond the brief's list: draw_key's rule, the frame numbers checked on every frame, a draw without frames, the
# replay refusal, and main's M2 record, log and skip.

def test_draw_key():
    assert F.draw_key(meta(CONCRETE, combo=52, frame=48)) == "c052_d09"
    assert F.draw_key({"combo": 3, "draw": 5}) == "c003_d05" and F.draw_key({"combo": 1234, "draw": 12}) == "c1234_d12"
    for bad in ({"combo": True, "draw": 1}, {"combo": 52, "draw": 9.0}, {"combo": -1, "draw": 0},
                {"combo": "52", "draw": 9}, {"combo": 52, "draw": None}):
        with pytest.raises(ValueError):
            F.draw_key(bad)
    with pytest.raises(KeyError):
        F.draw_key({"combo": 52})

@pytest.mark.parametrize("field, value", [("combo", 2), ("frame", 6), ("draw", 2), ("draw", None)],
                         ids=["combo", "frame", "draw", "no_draw"])
def test_every_frame_gives_its_folder_numbers(tmp_path, field, value):
    bad = meta(NOT_CONCRETE, combo=1, frame=7)          # c001/f0007, of the draw c001_d01
    if value is None:
        del bad[field]
    else:
        bad[field] = value
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID}, frames={**frames_of(0, range(5)), "c001/f0007": bad})
    with pytest.raises(ValueError) as refusal:          # a frame of another draw is checked all the same
        F.select_draws(ds, ["c000_d00"])
    assert os.path.join(ds, "frames", "c001", "f0007", "meta.json") in str(refusal.value)

def test_select_draws_refuses_a_draw_without_frames(tmp_path):
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID}, frames=frames_of(1, range(10)))
    with pytest.raises(ValueError) as refusal:
        F.select_draws(ds, ["c001_d01", "c001_d02", "c002_d00"])
    assert "c001_d02, c002_d00" in str(refusal.value) and "c001_d01" not in str(refusal.value)

def test_select_draws_refuses_a_replay_dataset_before_any_frame_is_read(tmp_path):
    ds = make_dataset(tmp_path, {"scene": P.SCENE_ID, "replay": {"x": 1}}, frames={"c000/f0000": "not json"})
    with pytest.raises(PermissionError):                # a ValueError here would mean a frame was read
        F.select_draws(ds, ["c000_d00"])

def test_main_m2_writes_the_list_and_then_leaves_it(tmp_path, monkeypatch, capsys):
    frames = {**frames_of(0, range(5), states=CONCRETE), **frames_of(1, range(4, 11))}   # c001_d00 to c001_d02
    frames["c001/f0006"] = meta(NOT_CONCRETE, combo=1, frame=6, mode="walk")
    frames["c001/f0008"] = meta(NOT_CONCRETE, combo=1, frame=8, mode="orbit")    # any other mode follows, sorted
    frames["c001/f0009"] = meta(NOT_CONCRETE, combo=1, frame=9, mode="drone")
    out = m2_places(tmp_path, monkeypatch, frames)
    F.main(["--dataset", "ds", "--milestone", "m2"])
    summary = "ds: 10 frames in 2 draws (target 7, walk 1, drone 1, orbit 1)"
    assert capsys.readouterr().out == summary + "\n"
    content = json.loads(out.read_text(encoding="utf-8"))
    config_sha = hashlib.sha256((tmp_path / "datasets" / "ds" / "config.json").read_bytes()).hexdigest()
    assert [r["key"] for r in content.pop("frames")] == [f"c000_f000{n}" for n in range(5)] + [
        f"c001_f000{n}" for n in range(5, 10)]
    assert content == {"dataset": "ds", "scene": P.SCENE_ID, "config_sha256": config_sha,
                       "draws": ["c000_d00", "c001_d01"],
                       "counts": {"frames": 10, "draws": 2, "target": 7, "walk": 1, "drone": 1, "orbit": 1},
                       "code": P.code_hashes("frame_ref.py", "camera.py", "paths.py"),
                       "versions": {"python": platform.python_version(), "numpy": np.__version__}}
    log = (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8")
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d [^\n]*\n", log) and str(out) in log
    assert "It held 7 target, 1 walk, 1 drone and 1 orbit frames, 10 in all." in log
    before = out.read_bytes()
    F.main(["--dataset", "ds", "--milestone", "m2"])    # the same list: left as it is, and nothing is logged
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and lines[0] == summary and lines[1].endswith("left as it is")
    assert out.read_bytes() == before and (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8") == log
    assert not (tmp_path / "isaac" / "m1").exists()


# M3 Task 5: the M3 list (every frame of M3_DRAWS with its site content records) and M2's minors 123 to 125

SITE_KEYS = ["id", "clutter_kind", "subkind", "storey", "obb", "plan", "box", "pixels"]


def test_m3_list_records(tmp_path, monkeypatch, capsys):
    # the "site" list of a synthetic dataset holds the clutter records only, in order, with no key "name"
    monkeypatch.setattr(P, "DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "isaac"))
    monkeypatch.setattr(F, "M3_DRAWS", ("c000_d00", "c001_d01"))
    names = [f"{MARK} {k}" for k in range(6)]
    frames = {**frames_of(0, range(5), clutter=[120, 30], props=[7], names=names), **frames_of(1, range(5, 10))}
    ds = make_dataset(tmp_path / "datasets" / "ds", {"scene": P.SCENE_ID}, frames)
    F.main(["--dataset", "ds", "--milestone", "m3"])
    out = tmp_path / "isaac" / "m3" / "ds" / "frames.json"
    assert capsys.readouterr().out == "ds: 10 frames in 2 draws (target 10, walk 0, drone 0)\n"
    content = json.loads(out.read_text(encoding="utf-8"))
    first = content["frames"][0]
    want = [{key: inst[key] for key in SITE_KEYS} for inst in frames["c000/f0000"]["instances"]
            if inst["kind"] == "clutter"]
    assert first["site"] == want and [s["id"] for s in want] == [2, 3] and content["frames"][5]["site"] == []
    assert {k: v for k, v in first.items() if k != "site"} == F.select_draws(ds, ["c000_d00"])[0]   # M2's record
    assert content["draws"] == ["c000_d00", "c001_d01"] and content["counts"] == {
        "frames": 10, "draws": 2, "target": 10, "walk": 0, "drone": 0}
    assert not has_key(content, "name") and MARK not in out.read_text(encoding="utf-8")
    assert "The M3 reference frame list" in (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8")
    (tmp_path / "datasets" / "ds" / "frames" / "c001" / "f0007" / "meta.json").write_text(    # rendered again
        json.dumps(meta(NOT_CONCRETE, combo=1, frame=7, exposure=1.05)), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        F.main(["--dataset", "ds", "--milestone", "m3"])
    text = str(stop.value)
    assert text.startswith(f"{out} holds another list; rename {out} to {out}.<YYYYmmdd-HHMM> first")
    for made in ("D:/isaac/out/m3/carryover/stages/ds", "D:/isaac/out/m3/full/encoded/ds",
                 str(out.parent / "carryover" / "report"), str(out.parent / "full" / "report")):
        assert made in text

def test_frame_ref_minors(tmp_path):
    # minor 123: _draw_of refuses a frame number that is no int (7.0 or true); minor 124: select_draws refuses one key
    # given as a str
    for folder, value in (("f0007", 7.0), ("f0001", True)):
        bad = meta(NOT_CONCRETE, combo=1, frame=int(folder[1:]))
        bad["frame"] = value
        with pytest.raises(ValueError, match="frame"):
            F._draw_of("c001", folder, str(tmp_path), bad)
    assert F._draw_of("c001", "f0007", str(tmp_path), meta(NOT_CONCRETE, combo=1, frame=7)) == "c001_d01"
    ds = make_dataset(tmp_path / "ds", {"scene": P.SCENE_ID}, frames=frames_of(0, range(5)))
    with pytest.raises(TypeError, match="one string"):
        F.select_draws(ds, "c000_d00")

@needs_dataset("gercekci-v2")
def test_real_m3_list():
    # 130 frames in 26 draws, the draws of M3_DRAWS, M2's 120 keys among them
    folder = os.path.join(P.DATASETS_DIR, "gercekci-v2")
    assert F.M3_DRAWS == F.M2_DRAWS + ("c022_d02", "c040_d02")
    recs = F.select_draws(folder, F.M3_DRAWS, site=True)
    draws = collections.Counter(r["draw"] for r in recs)
    assert len(recs) == 130 and sorted(draws) == sorted(F.M3_DRAWS) and set(draws.values()) == {5}
    m2 = {r["key"] for r in F.select_draws(folder, F.M2_DRAWS)}
    assert len(m2) == 120 and m2 <= {r["key"] for r in recs}
    assert collections.Counter(r["mode"] for r in recs) == {"target": 78, "walk": 36, "drone": 16}
    sites = [s for r in recs for s in r["site"]]
    assert sites and all(list(s) == SITE_KEYS for s in sites) and not has_key(recs, "name")
