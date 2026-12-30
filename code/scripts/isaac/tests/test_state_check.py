"""M2 Task 4 and M3 Task 5: the dataset check of states, props and site content (state_check), on synthetic frames
and on frames of gercekci-v2.

The synthetic scene has two storeys. Storey 0 is stripping, with columns 0 and 1; storey 1 is formwork_deck, with its
floor slab 2, wall 4 and one shoring prop under slab 3 of the storey above, which lies one past the last storey. Its
frame records are literal. The element map is node's: the frozen stages.js (stages_ref.mjs, the effective case with
the front FRONT and the geometry seed 20261129) puts column 0 in stripping_partial with the open face -v and column 1
in formwork, and at the seed 1 column 0's open face would be -u. The other values follow the contract: the slab above
a stripping storey is cast (slab 2 concrete), the slab above a formwork_deck storey is drawn as its formwork (slab 3),
the one prop stands on the grid point (0.6, 0.6) with the id 5 after the five elements, and the clutter item has 6.
The port places no site content on this small scene, so the synthetic tests take the stand_in fixture: the page's
layout as clutter.page_layout gives it (its props included), with the site item ITEM (id 6) in place of its empty item
list; frame()'s clutter record is ITEM's as the browser writes it. The real tests use the port as it is.
"""
import copy

import collections
import hashlib
import json
import os
import platform
import re

import numpy as np
import pytest

import clutter
import frame_ref as F
import paths as P
import scene_pkg
import state_check
import states
from conftest import NEEDS_SCENE, box_vertices, element_record, make_dataset, meta, needs_dataset, write_package

FRONT = {"share": 0.5, "frontDir": 0, "halfShare": 0.5, "frontSeed": 7}
STATES = ["stripping", "formwork_deck"]
SEEDS = {"geometry": 20261129, "plywood": 1, "clutter": 1}        # at seed 1 column 0's open face would be -u
SQUARE = [[0.0, 0.0], [1.2, 0.0], [1.2, 1.2], [0.0, 1.2]]         # slabs 2 and 3: one grid point, (0.6, 0.6)
MARK = "NAME-MARK"                                                 # in the synthetic storey names
NO_MISMATCH = dict.fromkeys(state_check.MISMATCHES, 0)
ITEM = {"id": 6, "kind": "bucket", "subkind": None, "storey": 1, "cls": "material",
        "obb": {"cx": 8.0, "cy": 1.5, "ux": 0.6, "uy": 0.8, "a": 0.2, "b": 0.15}, "z0": 3.0, "z1": 3.3, "parts": []}
REAL_PAGE_LAYOUT = clutter.page_layout


def column_obb(cx) -> dict:
    """The obb of a 0.5 x 0.4 m column at (cx, 3.0)."""
    return {"cx": cx, "cy": 3.0, "ux": 1.0, "uy": 0.0, "a": 0.25, "b": 0.2}


def write_scene(folder) -> str:
    """Write the synthetic scene package into folder: columns 0 and 1 of storey 0 at x 1.0 and 9.0, slab 2 of storey
    1 and slab 3 of storey 2 on SQUARE, wall 4 of storey 1, two storey records whose names hold MARK, and the bounds
    (0, 0, 0) to (10, 4, 6), so that the prop grid starts at (0.6, 0.6)."""
    els = [element_record(0, "column", 0, 0, 36, 0.0, 3.0, obb=column_obb(1.0)),
           element_record(1, "column", 0, 36, 36, 0.0, 3.0, obb=column_obb(9.0)),
           dict(element_record(2, "slab", 1, 72, 36, 2.8, 3.0), footprint=SQUARE),
           dict(element_record(3, "slab", 2, 108, 36, 5.8, 6.0), footprint=SQUARE),
           element_record(4, "wall", 1, 144, 36, 3.0, 5.8,
                          obb={"cx": 6.0, "cy": 3.0, "ux": 1.0, "uy": 0.0, "a": 1.0, "b": 0.1})]
    verts = np.concatenate([box_vertices(1.0, 3.0, 0.25, 0.2, 0.0, 3.0), box_vertices(9.0, 3.0, 0.25, 0.2, 0.0, 3.0),
                            box_vertices(0.6, 0.6, 0.6, 0.6, 2.8, 3.0), box_vertices(0.6, 0.6, 0.6, 0.6, 5.8, 6.0),
                            box_vertices(6.0, 3.0, 1.0, 0.1, 3.0, 5.8)])
    storeys = [{"index": k, "name": f"{MARK} {k}", "elevation": 3.0 * k, "next_elevation": 3.0 * k + 3.0,
                "floor_top": 3.0 * k, "soffit": 3.0 * k + 2.7} for k in range(2)]
    return write_package(folder, els, verts, storeys=storeys, bounds={"min": [0.0, 0.0, 0.0], "max": [10.0, 4.0, 6.0]})


def record(id, kind, role, storey, state, storey_state, open_faces, plan) -> dict:  # noqa: A002 (meta.json's key)
    """An instance record as datagen_run.js frameMeta writes it, with the fields that state_check reads (group = id,
    100 pixels)."""
    return {"id": id, "group": id, "kind": kind, "role": role, "storey": storey, "state": state,
            "storey_state": storey_state, "open_faces": open_faces, "pixels": 100, "plan": plan}


def site_record(item, storey_state) -> dict:
    """The browser's instance record of the site item item (datagen_run.js describeInstances): kind clutter, group =
    id, clutter_kind, subkind, storey, storey_state, plan [cx, cy], obb, box and pixels."""
    return {**record(item["id"], "clutter", None, item["storey"], None, storey_state, None,
                     [item["obb"]["cx"], item["obb"]["cy"]]),
            "clutter_kind": item["kind"], "subkind": item["subkind"], "obb": dict(item["obb"]), "box": [10, 20, 30, 40]}


@pytest.fixture
def stand_in(monkeypatch):
    """clutter.page_layout as it is, with [ITEM] as the layout's items (the props and everything else kept)."""
    def page_layout(pkg, eff, scene_draw, vehicle=None):
        real = REAL_PAGE_LAYOUT(pkg, eff, scene_draw, vehicle)
        return real._replace(layout=real.layout._replace(items=[copy.deepcopy(ITEM)]))
    monkeypatch.setattr(clutter, "page_layout", page_layout)


def check(pkg, m) -> collections.Counter:
    """state_check.check_frame of m with a layouts cache of its own."""
    return state_check.check_frame(pkg, m, {})


def frame() -> dict:
    """The synthetic scene's frame record as the browser writes it: the storey states STATES with the front FRONT on
    storey 0, the seeds SEEDS, storey names that hold MARK, and the records of the five elements, the prop and a
    clutter item."""
    m = meta(STATES, mixed=[FRONT], seeds=SEEDS, names=[f"{MARK} {k}" for k in range(2)])
    m["instances"] = [
        record(0, "element", "column", 0, "stripping_partial", "stripping", ["-v"], [1.0, 3.0]),   # node's half state
        record(1, "element", "column", 0, "formwork", "stripping", [], [9.0, 3.0]),
        record(2, "element", "slab", 1, "concrete", "formwork_deck", None, None),
        record(3, "element", "slab", 2, "formwork", None, None, None),           # one past the last storey
        record(4, "element", "wall", 1, "formwork", "formwork_deck", [], [6.0, 3.0]),
        record(5, "prop", "prop", 1, "prop", "formwork_deck", None, [0.6, 0.6]),
        site_record(ITEM, "formwork_deck")]
    return m


@pytest.fixture
def pkg(tmp_path):
    """The synthetic scene package, written under tmp_path and read with scene_pkg.load_scene."""
    return scene_pkg.load_scene(write_scene(tmp_path / "scene"))


def test_matching_frame_has_no_mismatch(pkg, stand_in):
    assert check(pkg, frame()) == collections.Counter()

def test_wrong_open_face_counted(pkg, stand_in):
    m = frame()
    m["instances"][0]["open_faces"] = ["+v"]
    assert check(pkg, m) == {"open_faces": 1}

def test_prop_plan_checked(pkg, stand_in):
    m = frame()
    m["instances"][5]["plan"] = [0.601, 0.6]
    assert check(pkg, m) == {"prop_plan": 1}

def test_no_name_printed(tmp_path, monkeypatch, capsys, stand_in):
    # a storey name in the synthetic meta (the storey records and the camera's) appears neither in the output nor in
    # the record nor in LOG.md, also when a frame has a mismatch
    wrong = frame()
    wrong["instances"][1]["state"] = "concrete"
    frames = {"c000/f0000": frame(), "c000/f0001": wrong}
    for m in frames.values():
        m["camera"].update(storey=0, storey_name=f"{MARK} 0")
    assert all(MARK in json.dumps(m) for m in frames.values())
    out = main_places(tmp_path, monkeypatch, frames)
    state_check.main(["--dataset", "ds"])
    printed = capsys.readouterr()
    assert printed.out == "ds: 2 frames, 14 instances checked, 1 mismatches\n" and printed.err == ""
    texts = (printed.out, out.read_text(encoding="utf-8"), (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8"))
    assert all(MARK not in text for text in texts) and '"name"' not in texts[1]
    assert json.loads(texts[1])["mismatches"] == dict(NO_MISMATCH, element_state=1)


# Beyond the brief's list: every mismatch key and what the port reads (requested, the storeys' mixed settings, the
# geometry seed), the plan tolerance, frames that cannot be checked, main's record, log, skip and stop rules, its reads,
# and frames of gercekci-v2.

def edit(path, value):
    """A change of the frame record: the value at path (keys and indices from the top) becomes value."""
    def change(m):
        for key in path[:-1]:
            m = m[key]
        m[path[-1]] = value
    return change


@pytest.mark.parametrize("change, expected", [
    (edit(["storeys", 1, "floor"], False), {"resolve": 1}),
    (edit(["storeys", 0, "slab_above"], False), {"resolve": 1}),
    (edit(["scene_draw", "mixed", 0], dict(FRONT, share=1.0)), {"mixed": 1}),      # the port reads the storeys' mixed
    (edit(["instances", 1, "state"], "concrete"), {"element_state": 1}),
    (edit(["instances", 1, "id"], 7), {"element_state": 1}),                        # no element of the scene
    (edit(["instances", 3, "storey_state"], "formwork_deck"), {"storey_state": 1}),
    (edit(["instances", 2, "open_faces"], []), {"open_faces": 1}),                  # a slab has none
    (edit(["instances", 4, "open_faces"], None), {"open_faces": 1}),                # a wall has a list
    (edit(["instances", 0, "open_faces"], ["-v", "+v"]), {"open_faces": 1}),
    (edit(["instances", 5, "id"], 6), {"prop_id": 1}),                              # past the one prop
    (edit(["instances", 5, "plan"], None), {"prop_plan": 1}),
    (edit(["instances", 5, "plan"], [0.6 + 5e-7, 0.6 - 5e-7]), {}),                 # 0.71e-6 m: within the tolerance
    (edit(["instances", 5, "plan"], [0.6 + 8e-7, 0.6 - 8e-7]), {"prop_plan": 1}),   # 1.13e-6 m, 0.8e-6 m per axis
    (edit(["instances", 6, "id"], 5), {"clutter_id": 1}),                           # the prop's id
    (edit(["scene_draw", "seeds", "geometry"], 1), {"open_faces": 1}),              # the half column's faces: -u
    (edit(["scene_draw", "requested", 1], "formwork_open"),                         # no prop; slab 3 does not exist
     {"resolve": 1, "storey_state": 2, "element_state": 1, "prop_id": 1, "clutter_storey_state": 1})],
    ids=["floor", "slab_above", "mixed", "element_state", "element_id", "storey_state", "slab_faces", "wall_faces",
         "column_faces", "prop_id", "no_plan", "plan_within", "plan_beyond", "clutter_id", "geometry_seed",
         "requested"])
def test_each_mismatch_counted_under_its_key(pkg, stand_in, change, expected):
    m = frame()
    change(m)
    assert check(pkg, m) == expected

@pytest.mark.parametrize("change, error", [
    (lambda m: m["storeys"].append(dict(m["storeys"][1], index=2)), ValueError),     # three storeys, the scene two
    (lambda m: m["instances"][6].update(kind="vehicle"), ValueError),
    (lambda m: m["storeys"][0].pop("floor"), KeyError)], ids=["storeys", "kind", "missing"])
def test_frame_that_cannot_be_checked(pkg, stand_in, change, error):
    m = frame()
    change(m)
    with pytest.raises(error):
        check(pkg, m)

def test_combinations_equal_takes_the_order():
    combos = [list(c) for c in states.enumerate_combinations(4, "realistic")]
    spec = {"chosen": [2, 5], "list": "realistic"}
    assert len(combos) == 77 and state_check.combinations_equal({**spec, "combinations": combos})
    for other in (combos[::-1], combos[:-1], combos[:-1] + [["empty"] * 4], None):
        assert not state_check.combinations_equal({**spec, "combinations": other})
    assert not state_check.combinations_equal(spec)


COMBINATIONS = [list(c) for c in states.enumerate_combinations(4, "realistic")]
CONFIG = {"scene": P.SCENE_ID, "chosen": [2, 5], "list": "realistic", "combinations": COMBINATIONS}


def main_places(tmp_path, monkeypatch, frames, config=None):
    """Point paths.DATASETS_DIR, SCENES_DIR and OUT_DIR at tmp_path, write the synthetic scene there as the base
    scene and the dataset "ds" with frames ({"cNNN/fNNNN": meta.json content}) and config (by default the base scene
    and the 77 realistic combinations of four storeys). Returns the path of its state_check.json."""
    monkeypatch.setattr(P, "DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(P, "SCENES_DIR", str(tmp_path / "scenes"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "isaac"))
    write_scene(tmp_path / "scenes" / P.SCENE_ID)
    make_dataset(tmp_path / "datasets" / "ds", config or CONFIG, frames)
    return tmp_path / "isaac" / "m3" / "ds" / "state_check.json"

def test_main_writes_the_record_and_then_leaves_it(tmp_path, monkeypatch, capsys, stand_in):
    out = main_places(tmp_path, monkeypatch, {"c000/f0000": frame(), "c003/f0012": frame(), "c003/f0013": None})
    state_check.main(["--dataset", "ds"])
    summary = "ds: 2 frames, 14 instances checked, 0 mismatches"
    assert capsys.readouterr().out == summary + "\n"
    config = tmp_path / "datasets" / "ds" / "config.json"
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "dataset": "ds", "scene": P.SCENE_ID, "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "combinations_equal": True, "frames": 2, "instances": {"element": 10, "prop": 2, "clutter": 2},
        "mismatches": NO_MISMATCH, "code": P.code_hashes(*state_check.CODE_FILES),
        "versions": {"python": platform.python_version(), "numpy": np.__version__}}
    assert set(state_check.CODE_FILES) == {"state_check.py", "clutter.py", "states.py", "parts.py", "jsnum.py",
                                           "scene_pkg.py", "frame_ref.py", "camera.py", "paths.py"}
    log = (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8")
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d [^\n]*\n", log) and str(out) in log
    assert ("compared the storey records of the 2 frame records of ds and their 14 instance records (10 element, "
            "2 prop and 2 site content records) with the Python port" in log and "found 0 mismatches" in log)
    before = out.read_bytes()
    state_check.main(["--dataset", "ds"])               # the same record: left as it is, and nothing is logged
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and lines[0] == summary and lines[1].endswith("left as it is")
    assert out.read_bytes() == before and (tmp_path / "isaac" / "LOG.md").read_text(encoding="utf-8") == log

def test_main_records_mismatches_and_another_combination_list(tmp_path, monkeypatch, capsys, stand_in):
    wrong = frame()
    edit(["instances", 6, "id"], 5)(wrong)
    out = main_places(tmp_path, monkeypatch, {"c000/f0000": wrong},
                      config={**CONFIG, "combinations": COMBINATIONS[::-1]})
    state_check.main(["--dataset", "ds"])
    assert capsys.readouterr().out == "ds: 1 frames, 7 instances checked, 1 mismatches\n"
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["combinations_equal"] is False and rec["mismatches"] == dict(NO_MISMATCH, clutter_id=1)
    assert "list of combinations did not match config.json's" in (tmp_path / "isaac" / "LOG.md").read_text(
        encoding="utf-8")

def test_main_stops_on_another_record(tmp_path, monkeypatch, stand_in):
    out = main_places(tmp_path, monkeypatch, {"c000/f0000": frame()})
    state_check.main(["--dataset", "ds"])
    before, log = out.read_bytes(), (tmp_path / "isaac" / "LOG.md").read_bytes()
    wrong = frame()
    edit(["instances", 0, "open_faces"], ["+u"])(wrong)
    (tmp_path / "datasets" / "ds" / "frames" / "c000" / "f0000" / "meta.json").write_text(json.dumps(wrong),
                                                                                          encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        state_check.main(["--dataset", "ds"])
    assert str(stop.value).endswith(f"rename {out} to {out}.<YYYYmmdd-HHMM> first")      # the file, not its folder
    assert out.read_bytes() == before and (tmp_path / "isaac" / "LOG.md").read_bytes() == log

def test_main_names_a_frame_that_cannot_be_checked(tmp_path, monkeypatch, stand_in):
    bad = frame()
    del bad["scene_draw"]["seeds"]
    main_places(tmp_path, monkeypatch, {"c000/f0000": frame(), "c002/f0007": bad})
    with pytest.raises(ValueError) as refusal:
        state_check.main(["--dataset", "ds"])
    assert os.path.join(str(tmp_path), "datasets", "ds", "frames", "c002", "f0007", "meta.json") in str(refusal.value)
    assert not (tmp_path / "isaac").exists()

def test_main_writes_nothing_without_frames_or_for_a_path(tmp_path, monkeypatch):
    main_places(tmp_path, monkeypatch, {"c000/f0000": None})
    with pytest.raises(SystemExit) as stop:
        state_check.main(["--dataset", "ds"])
    assert str(stop.value) == "ds: no frame; nothing written"
    for name in ("..", "../ds", os.path.join("ds", "frames")):
        with pytest.raises(SystemExit) as stop:         # argparse refuses a path as the name: exit status 2
            state_check.main(["--dataset", name])
        assert stop.value.code == 2
    assert not (tmp_path / "isaac").exists()

def test_main_refuses_a_replay_dataset_before_any_frame_is_read(tmp_path, monkeypatch):
    main_places(tmp_path, monkeypatch, {"c000/f0000": "not json"},
                config={**CONFIG, "replay": {"x": 1}})
    with pytest.raises(PermissionError):                # a ValueError here would mean a frame was read
        state_check.main(["--dataset", "ds"])
    assert not (tmp_path / "isaac").exists()

def test_every_dataset_read_passes_the_read_guard(tmp_path, monkeypatch, stand_in):
    main_places(tmp_path, monkeypatch, {"c000/f0000": frame(), "c001/f0002": frame(), "c001/f0003": None})
    ds = str(tmp_path / "datasets" / "ds")
    guard, seen = P.check_allowed, []
    monkeypatch.setattr(P, "check_allowed", lambda path: seen.append(os.path.abspath(path)) or guard(path))
    state_check.main(["--dataset", "ds"])
    expected = ["config.json", "config.json", "config.json", "frames", os.path.join("frames", "c000"),
                os.path.join("frames", "c001"),
                os.path.join("frames", "c000", "f0000", "meta.json"),
                os.path.join("frames", "c001", "f0002", "meta.json")]
    assert sorted(os.path.relpath(p, ds) for p in seen if p.startswith(ds + os.sep)) == sorted(expected)  # no image

@needs_dataset("gercekci-v2")
@NEEDS_SCENE
def test_real_frames_match():
    # frames of each mode with fronts, both half states, props and clutter: no mismatch; and the port's combination
    # list equals config.json's
    folder = os.path.join(P.DATASETS_DIR, "gercekci-v2")
    config = F.confirm_base_dataset(folder)
    assert state_check.combination_spec(config) == (4, "realistic") and state_check.combinations_equal(config)
    pkg = scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    kinds, element_states, layouts = collections.Counter(), set(), {}
    for key in ("c052_f0048", "c062_f0009", "c029_f0015", "c039_f0021", "c003_f0029"):
        m = F._checked_meta(os.path.join(folder, "frames", *key.split("_"), "meta.json"))
        assert state_check.check_frame(pkg, m, layouts) == collections.Counter(), key
        kinds.update(inst["kind"] for inst in m["instances"])
        element_states.update(inst["state"] for inst in m["instances"] if inst["kind"] == "element")
    assert set(kinds) == {"element", "prop", "clutter"}
    assert {"stripping_partial", "erection_partial", "formwork", "concrete"} <= element_states


# M3 Task 5: the site content records against the port's items, PORT-1 and M2's minors 115 and 116

@pytest.mark.parametrize("change, expected", [
    (None, {}),
    (edit(["instances", 6, "clutter_kind"], "debris"), {"clutter_kind": 1}),
    (edit(["instances", 6, "subkind"], "bags"), {"clutter_subkind": 1}),
    (edit(["instances", 6, "storey"], 0), {"clutter_storey": 1}),
    (edit(["instances", 6, "group"], 7), {"clutter_group": 1}),
    (edit(["instances", 6, "storey_state"], "stripping"), {"clutter_storey_state": 1}),
    (edit(["instances", 6, "plan"], [8.0, 1.6]), {"clutter_plan": 1}),
    (edit(["instances", 6, "obb", "cx"], 8.0 + 1e-9), {"clutter_obb": 1}),        # cx and cy exactly
    (edit(["instances", 6, "id"], 7), {"clutter_missing": 1})],                    # an id the port lacks
    ids=["matching", "kind", "subkind", "storey", "group", "storey_state", "plan", "cx", "missing"])
def test_site_records_checked(pkg, stand_in, change, expected):
    m = frame()
    if change:
        change(m)
    assert check(pkg, m) == expected

@pytest.mark.parametrize("key", ["ux", "uy", "a", "b"])
def test_site_obb_tolerance(pkg, stand_in, key):
    # ux, uy, a and b within 1e-12 (the browser's V8 differs from node's by a last bit there)
    near, far = frame(), frame()
    near["instances"][6]["obb"][key] += 1e-13
    far["instances"][6]["obb"][key] += 1e-11
    assert check(pkg, near) == {} and check(pkg, far) == {"clutter_obb": 1}
    for bad in (None, {"cx": 8.0, "cy": 1.5}, [8.0, 1.5]):
        m = frame()
        m["instances"][6]["obb"] = bad
        assert check(pkg, m) == {"clutter_obb": 1}

def test_port1_config():
    # n = chosen[1] - chosen[0] + 1 and the list come from config.json; a config without them is refused
    assert state_check.combination_spec({"chosen": [2, 5], "list": "realistic"}) == (4, "realistic")
    assert state_check.combination_spec({"chosen": [0, 5], "list": "all"}) == (6, "all")
    for bad in ({}, {"chosen": [2, 5]}, {"list": "realistic"}, {"chosen": [5, 2], "list": "realistic"},
                {"chosen": [2.0, 5], "list": "realistic"}, {"chosen": [2, 5, 6], "list": "realistic"},
                {"chosen": [2, 5], "list": 3}, {"chosen": [True, 5], "list": "realistic"}):
        with pytest.raises(ValueError):
            state_check.combination_spec(bad)

def test_main_refuses_a_config_without_its_combination_rule(tmp_path, monkeypatch, stand_in):
    main_places(tmp_path, monkeypatch, {"c000/f0000": frame()}, config={"scene": P.SCENE_ID, "combinations": []})
    with pytest.raises(ValueError, match="chosen"):
        state_check.main(["--dataset", "ds"])
    assert not (tmp_path / "isaac").exists()

def test_page_props_equal_draw_parts(pkg):
    # minor 115: the props come from page_layout, and they are draw_parts' props
    import parts
    m = frame()
    eff = states.effective_for_draw(pkg.elements, 2, m["scene_draw"]["requested"],
                                    [s["mixed"] for s in m["storeys"]], m["scene_draw"]["seeds"]["geometry"])
    page = clutter.page_layout(pkg, eff, m["scene_draw"])
    assert [p for _, p in page.props] == parts.draw_parts(pkg, eff).props and len(page.props) == 1

@pytest.mark.parametrize("mixed, expected", [
    (None, {"mixed": 1}), ([FRONT], {"mixed": 1}), ([FRONT, None, None], {"mixed": 1}), ([FRONT, None], {})],
    ids=["null", "short", "long", "right"])
def test_mixed_list_rule(pkg, stand_in, mixed, expected):
    # minor 116: a null or wrong-length scene_draw.mixed counts as a mismatch on the storey that has mixed settings
    m = frame()
    m["scene_draw"]["mixed"] = mixed
    assert check(pkg, m) == expected
