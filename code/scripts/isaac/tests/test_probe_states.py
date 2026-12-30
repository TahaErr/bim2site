"""M2 Task 8: the Isaac probe of stage switching (probe_states), in the project environment without Isaac.

The import test pins that importing probe_states loads no Isaac, USD or label module (the Isaac side loads inside
run). The checks run on synthetic 4 x 6 captures; load_plan and run_folder on synthetic inputs in pytest's temp
folder; run() with stand-ins for Kit, Replicator and the render calls of isaac_app and render_frames.
"""
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import types

import numpy as np
import pytest

import isaac_app as A
import paths as P
import probe_states as PS
import render_frames as RF
import smoke_cube as SC
from conftest import ISAAC_DIR, import_closure, raise_

H, W = 4, 6
BODY0, BODY1 = "/World/Building/Storey_0/E0000", "/World/Building/Storey_0/E0001"
GROUND = "/World/Ground"
PANEL1, PROP0 = "/World/Parts/E0001/panel", "/World/Parts/Prop_0000/outer_0"
EMPTY_KEY, EMPTY_DRAW = "c000_f0000", "c000_d00"
PARTS_KEY, PARTS_DRAW = "c052_f0048", "c052_d09"
# the first open's capture: element 0's body (a column) and the ground
EMPTY = [(np.s_[0:2, 0:3], "column", BODY0, 5.0), (np.s_[2:4, :], "ground", GROUND, 7.0)]
# the switched draw's capture: element 0's body, a panel of element 1 (whose body is hidden), a prop and the ground
PARTS = [(np.s_[0:2, 0:3], "column", BODY0, 5.0), (np.s_[0:2, 3:5], "panel", PANEL1, 4.0),
         (np.s_[2:4, 0:2], "prop", PROP0, 3.0), (np.s_[2:4, 2:], "ground", GROUND, 7.0)]
BASE_VALUES = {BODY0: 1, BODY1: 2, GROUND: 0}
PARTS_VALUES = {PANEL1: 2, PROP0: 3}
AFTER_RESET = {"/rtx/rendermode": "RealTimePathTracing", "/rtx/post/aa/op": 0, "/rtx/post/dlss/execMode": 0}
READING = {"carb": AFTER_RESET, "render_product": {"path": "/Render/RP", A.AA_ATTR: "none", A.AA_LIMITED_OPS: False}}


def capture(items, offset=0):
    """A 4 x 6 capture as isaac_app.capture returns it: background (semantic and instance id 0, depth inf) and, per
    item (region, class name, prim path, depth), its pixels with the semantic id of its position (1, 2, ...) and the
    instance id of its position + offset, so that raw instance ids can change between stage opens."""
    sem, inst = np.zeros((H, W), np.uint32), np.zeros((H, W), np.uint32)
    depth = np.full((H, W), np.inf, np.float32)
    sem_map, inst_map = {"0": {"class": "BACKGROUND"}}, {"0": "BACKGROUND"}
    for i, (region, name, path, d) in enumerate(items, start=1):
        sem[region], inst[region], depth[region] = i, i + offset, d
        sem_map[str(i)], inst_map[str(i + offset)] = {"class": name}, path
    return {"rgba": np.zeros((H, W, 4), np.uint8), "sem": (sem, sem_map), "inst": (inst, inst_map), "depth": depth}


def classes(items, offset=0):
    return SC.classes(capture(items, offset))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return sha(f.read())


def frame(key, draw):
    """A frame record of M2's frames.json with the fields the probe reads."""
    return {"dataset": PS.DATASET, "key": key, "draw": draw, "mode": "target",
            "pose": {"x": 1.0, "y": 2.0, "z": 1.5, "h": 1.5, "yaw_deg": 30.0, "pitch_deg": 2.0, "roll_deg": 0.0},
            "scene_draw": {"seeds": {"geometry": int(draw[-2:])}, "requested": ["concrete"]}}


def write_inputs(root, change=None) -> dict:
    """The probe's synthetic inputs under root, after change(docs) edits the documents: frames.json with the records
    of EMPTY_KEY, PARTS_KEY and one more; a base manifest of two elements (BASE_VALUES) with its scene.usdc; and per
    draw stages/<draw>/inset/ with stage.usdc and a manifest whose sha256 values are those of the files written
    (docs["draws"][draw] holds its hidden ids and path_value and may replace any other field; docs["root"] is root
    with forward slashes). Returns the arguments of load_plan: {"frames_path", "stages_dir", "probe_dir"}."""
    root = str(root).replace("\\", "/")
    base_usd, base_path = f"{root}/base/scene.usdc", f"{root}/base/manifest.json"
    docs = {"root": root, "frames": {"dataset": PS.DATASET, "scene": P.SCENE_ID,
                       "frames": [frame(EMPTY_KEY, EMPTY_DRAW), frame("c000_f0001", EMPTY_DRAW),
                                  frame(PARTS_KEY, PARTS_DRAW)]},
            "base": {"scene_id": P.SCENE_ID, "usd": base_usd.replace("/", "\\"),
                     "elements": [{"id": 0, "path": BODY0}, {"id": 1, "path": BODY1}],
                     "path_value": dict(BASE_VALUES)},
            "draws": {EMPTY_DRAW: {"hidden": [], "path_value": {}},
                      PARTS_DRAW: {"hidden": [1], "path_value": dict(PARTS_VALUES)}}}
    if change is not None:
        change(docs)
    os.makedirs(f"{root}/base")
    files = {base_usd: b"#usda 1.0 base", base_path: json.dumps(docs["base"]).encode("utf-8")}
    records = {r["key"]: r for r in docs["frames"]["frames"]}
    for draw, over in docs["draws"].items():
        folder = f"{root}/stages/{draw}/inset"
        os.makedirs(folder)
        stage = f"{folder}/stage.usdc"
        files[stage] = f"#usda 1.0 {draw}".encode("utf-8")
        record = next((r for r in records.values() if r["draw"] == draw), {})       # none when change dropped it
        manifest = {"dataset": PS.DATASET, "draw": draw, "flavour": "inset",
                    "base": {"manifest": base_path, "manifest_sha256": sha(files[base_path]), "usd": base_usd,
                             "usd_sha256": sha(files[base_usd])},
                    "usd": stage, "usd_sha256": sha(files[stage]), "scene_draw": record.get("scene_draw"), **over}
        files[f"{folder}/manifest.json"] = json.dumps(manifest).encode("utf-8")
    files[f"{root}/frames.json"] = json.dumps(docs["frames"]).encode("utf-8")
    for path, data in files.items():
        with open(path, "wb") as f:
            f.write(data)
    return {"frames_path": f"{root}/frames.json", "stages_dir": f"{root}/stages", "probe_dir": f"{root}/probe"}


ISAAC = {"version": "6.2.0.0", "build": "6.2.0-rc.14+test"}


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "isaac_release", lambda: dict(ISAAC))
    return PS.load_plan(**write_inputs(tmp_path))


# the imports

def test_importing_probe_states_loads_no_isaac_and_no_label_module():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import probe_states; print(sorted(name for name in "
            "('carb', 'draw_usd', 'encode', 'inset', 'isaacsim', 'labels', 'look', 'meshes', 'omni', 'parts', 'pxr', "
            "'scene_usd', 'states') if name in sys.modules))")
    r = subprocess.run([sys.executable, "-B", "-c", code, ISAAC_DIR], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == "[]\n", r.stderr


def test_probe_states_uses_the_helpers_of_other_modules_without_copies():
    for name in ("say", "seconds", "read_json", "read_bytes", "write_new", "shown", "Refusal", "run_session",
                 "stop_line", "rename_text", "json_bytes", "make_folder", "place_sizes", "folder_size", "check_places",
                 "open_scene", "pose_camera", "checked_settings", "isaac_release", "classes", "entry", "class_name",
                 "encode_semantic", "encode_instance", "release"):
        assert not hasattr(PS, name), name


def test_code_files_cover_the_imports():
    # CODE_FILES is probe_states.py and every scripts/isaac module that it imports, directly or through another
    # module, imports inside functions included (smoke_cube's bring scene_usd, inset and scene_pkg, render_frames
    # brings frame_ref since M2 Task 9, and scene_usd brings look and jsnum since M2 Task 13)
    closure = import_closure("probe_states.py")
    assert len(PS.CODE_FILES) == len(set(PS.CODE_FILES)) and set(PS.CODE_FILES) == closure == {
        "probe_states.py", "isaac_app.py", "camera.py", "paths.py", "render_frames.py", "frame_ref.py", "smoke_cube.py",
        "encode.py", "labels.py", "scene_usd.py", "inset.py", "scene_pkg.py", "look.py", "jsnum.py"}


def test_the_arguments():
    assert vars(PS.parse_args([])) == {}
    with pytest.raises(SystemExit) as stop:
        PS.parse_args(["--keys", "c000_f0000"])
    assert stop.value.code == 2


def test_the_sequence_opens_the_empty_draw_again_after_the_parts_draw():
    assert PS.SEQUENCE == ((EMPTY_KEY, EMPTY_DRAW), (PARTS_KEY, PARTS_DRAW), (EMPTY_KEY, EMPTY_DRAW))
    assert PS.PROBE_DIR == "D:/isaac/out/m2/probe" and PS.STAGES_DIR == "D:/isaac/out/m2/stages/gercekci-v2"


# the run folder and the inputs

def test_run_folder_counts_up(tmp_path):
    root = str(tmp_path / "probe")
    assert PS.run_folder(root) == f"{root}/states_run_1"                 # no probe folder yet
    os.makedirs(root)
    assert PS.run_folder(root) == f"{root}/states_run_1"
    for name in ("states_run_1", "states_run_3.20261207-1700", "states_run_x", "other_run_9"):
        os.makedirs(os.path.join(root, name))
    assert PS.run_folder(root) == f"{root}/states_run_4"                 # a renamed run counts, no gap is filled
    with open(os.path.join(root, "states_run_7"), "wb"):                # a file of that name counts too
        pass
    assert PS.run_folder(root) == f"{root}/states_run_8"


def test_load_plan(plan, tmp_path):
    root = str(tmp_path).replace("\\", "/")
    assert set(plan) == {"records", "draws", "inputs", "folder", "code", "isaac"}
    assert set(plan["records"]) == {EMPTY_KEY, PARTS_KEY} and plan["records"][PARTS_KEY]["draw"] == PARTS_DRAW
    assert plan["folder"] == f"{root}/probe/states_run_1" and plan["isaac"] == ISAAC
    assert plan["code"] == P.code_hashes(*PS.CODE_FILES)
    parts = plan["draws"][PARTS_DRAW]
    assert parts["manifest"]["hidden"] == [1] and parts["base"]["elements"][1]["path"] == BODY1
    assert parts["path_value"] == {**BASE_VALUES, **PARTS_VALUES}          # the union of the base's and the draw's
    assert plan["draws"][EMPTY_DRAW]["path_value"] == BASE_VALUES
    inputs = plan["inputs"]
    assert inputs["frames.json"] == {"path": f"{root}/frames.json", "sha256": file_sha(f"{root}/frames.json")}
    manifest = f"{root}/stages/{PARTS_DRAW}/inset/manifest.json"
    assert inputs["draw_manifests"][PARTS_DRAW] == {"path": manifest, "sha256": file_sha(manifest)}
    assert set(inputs["draw_manifests"]) == {EMPTY_DRAW, PARTS_DRAW}
    assert inputs["base_manifests"] == {f"{root}/base/manifest.json": file_sha(f"{root}/base/manifest.json")}


def drop(key):
    def change(docs):
        docs["frames"]["frames"] = [r for r in docs["frames"]["frames"] if r["key"] != key]
    return change


def other_draw(docs):
    docs["frames"]["frames"][0]["draw"] = "c000_d01"


def no_pose(docs):
    del next(r for r in docs["frames"]["frames"] if r["key"] == PARTS_KEY)["pose"]


def other_dataset(docs):
    docs["frames"]["dataset"] = "other"


def other_flavour(docs):
    docs["draws"][PARTS_DRAW]["flavour"] = "flat"


def other_scene_draw(docs):
    docs["draws"][PARTS_DRAW]["scene_draw"] = {"seeds": {"geometry": 99}}


def other_scene(docs):
    docs["base"]["scene_id"] = "0123456789abcdef"


def shared_path(docs):
    docs["draws"][PARTS_DRAW]["path_value"][BODY0] = 1


def missing_stage(docs):
    docs["draws"][PARTS_DRAW]["usd"] = docs["root"] + "/stages/elsewhere/stage.usdc"


@pytest.mark.parametrize("change,words", [(drop(PARTS_KEY), "no record c052_f0048"),
                                          (other_draw, "c000_f0000 belongs to the draw 'c000_d01', not 'c000_d00'"),
                                          (no_pose, "c052_f0048 has no pose in frames.json"),
                                          (other_dataset, "not the frame list of gercekci-v2"),
                                          (other_flavour, "is not the inset stage of gercekci-v2's draw c052_d09"),
                                          (other_scene_draw, "scene_draw differs from frames.json's"),
                                          (other_scene, "not a base manifest of the scene e5127354c1703815"),
                                          (shared_path, "both name /World/Building/Storey_0/E0000"),
                                          (missing_stage, "no stage file")])
def test_load_plan_refusals(tmp_path, monkeypatch, change, words):
    monkeypatch.setattr(RF, "isaac_release", lambda: dict(ISAAC))
    with pytest.raises(SystemExit) as stop:
        PS.load_plan(**write_inputs(tmp_path, change))
    assert words in str(stop.value)


def test_load_plan_refuses_missing_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "isaac_release", lambda: raise_(AssertionError("not reached")))
    with pytest.raises(SystemExit, match="no frames.json"):
        PS.load_plan(str(tmp_path / "frames.json"), str(tmp_path), str(tmp_path))
    args = write_inputs(tmp_path)
    with pytest.raises(SystemExit, match="no draw manifest of c000_d00"):
        PS.load_plan(args["frames_path"], str(tmp_path / "elsewhere"), args["probe_dir"])


# the checks on synthetic captures

def open_record(**over):
    """An open record as open_draw fills it, every condition of check 1 met."""
    record = {"key": EMPTY_KEY, "draw": EMPTY_DRAW, "stage": "D:/s/stage.usdc", "base_usd": "C:/b/scene.usdc",
              "sha256": {"stage": "1", "base_usd": "2", "base_manifest": "3"},
              "manifest_sha256": {"stage": "1", "base_usd": "2", "base_manifest": "3"},
              "opened": True, "refusal": None, "sublayers": ["C:\\b\\scene.usdc"], "after_reset": dict(AFTER_RESET),
              "render_product": "/Render/RP", "new_render_product": True, "before_capture": copy.deepcopy(READING),
              "open_s": 1.5, "first_capture_s": 2.5}
    record.update(over)
    return record


def test_check_open_passes_when_each_open_meets_every_condition():
    ok, detail = PS.check_open([open_record(), open_record(key=PARTS_KEY, draw=PARTS_DRAW), open_record()])
    assert ok is True and detail["opens"] == 3 and detail["expected"] == 3
    assert detail["failures"] == [[], [], []]


@pytest.mark.parametrize("over,words", [
    ({"opened": False}, "the stage did not open"),
    ({"sha256": {"stage": "1", "base_usd": "9", "base_manifest": "3"}}, "base_usd sha256 9 is not the manifest's 2"),
    ({"sha256": {"stage": "1", "base_usd": "2", "base_manifest": "8"}},
     "base_manifest sha256 8 is not the manifest's 3"),
    ({"sha256": {"stage": "7", "base_usd": "2", "base_manifest": "3"}}, "stage sha256 7 is not the manifest's 1"),
    ({"sublayers": ["C:/b/other.usdc"]}, "the stage's sublayers ['C:/b/other.usdc'] are not the manifest's base"),
    ({"sublayers": []}, "the stage's sublayers [] are not the manifest's base"),
    ({"after_reset": {**AFTER_RESET, "/rtx/post/aa/op": 3}}, "/rtx/post/aa/op read 3 after reset_render_settings()"),
    ({"new_render_product": False}, "the render product of an earlier open was used again"),
    ({"before_capture": None}, "no render settings were read before the capture"),
    ({"before_capture": {"render_product": {A.AA_ATTR: "dlss", A.AA_LIMITED_OPS: True}}},
     "the render product read 'dlss' and True before the capture, not 'none' and False"),
    ({"refusal": "open_stage could not open x"}, "the probe stopped here: open_stage could not open x")])
def test_check_open_fails_on_each_condition(over, words):
    ok, detail = PS.check_open([open_record(), open_record(**over), open_record()])
    assert ok is False and detail["failures"][0] == [] and detail["failures"][2] == []
    assert any(words in failure for failure in detail["failures"][1]), detail["failures"][1]


def test_check_open_fails_when_the_probe_stopped_before_the_last_open():
    ok, detail = PS.check_open([open_record(), open_record()])
    assert ok is False and (detail["opens"], detail["expected"]) == (2, 3)


def test_check_parts():
    ok, detail = PS.check_parts(classes(PARTS), classes(EMPTY))
    assert ok is True
    assert detail["parts_capture"] == {"panel": 4, "formwork": 0, "rebar": 0, "prop": 4, "kicker": 0}
    assert detail["empty_capture"] == {"panel": 0, "formwork": 0, "rebar": 0, "prop": 0, "kicker": 0}


@pytest.mark.parametrize("parts,empty", [
    ([item for item in PARTS if item[1] != "prop"], EMPTY),             # no prop pixel
    ([item for item in PARTS if item[1] != "panel"], EMPTY),            # no panel pixel
    (PARTS, EMPTY + [(np.s_[3:4, 5:6], "kicker", "/World/Parts/E0000/kicker", 6.0)]),     # a part class in c000
    (PARTS, EMPTY + [(np.s_[3:4, 5:6], "formwork", "/World/Parts/E0000/soldier", 6.0)])])
def test_check_parts_fails(parts, empty):
    assert PS.check_parts(classes(parts), classes(empty))[0] is False


def test_check_parts_fails_on_a_refused_semantic_map():
    refused = capture(PARTS)
    refused["sem"][1]["2"] = {"class": "panel,prop"}
    ok, detail = PS.check_parts(SC.classes(refused), classes(EMPTY))
    assert ok is False and "joins several labels" in detail["parts_refusal"]


def test_check_hidden_passes_when_the_hidden_host_shows_only_through_its_parts(plan):
    draw = plan["draws"][PARTS_DRAW]
    ok, detail = PS.check_hidden(capture(PARTS), draw["base"], draw["manifest"], draw["path_value"])
    assert ok is True
    assert detail == {"hidden_bodies": 1, "listed_bodies": [], "hidden_value_pixels": 4, "elsewhere_pixels": 0,
                      "elsewhere_paths": []}


def test_check_hidden_fails_when_a_hidden_body_is_listed_or_seen(plan):
    draw = plan["draws"][PARTS_DRAW]
    listed = capture(PARTS)
    listed["inst"][1]["99"] = BODY1                     # named in idToLabels, no pixel
    ok, detail = PS.check_hidden(listed, draw["base"], draw["manifest"], draw["path_value"])
    assert ok is False and detail["listed_bodies"] == [BODY1] and detail["elsewhere_pixels"] == 0
    seen = capture(PARTS + [(np.s_[3:4, 5:6], "column", BODY1, 6.0)])
    ok, detail = PS.check_hidden(seen, draw["base"], draw["manifest"], draw["path_value"])
    assert ok is False and detail["listed_bodies"] == [BODY1]
    assert (detail["hidden_value_pixels"], detail["elsewhere_pixels"], detail["elsewhere_paths"]) == (5, 1, [BODY1])


def test_check_switch_compares_encoded_values_not_raw_ids():
    ok, detail = PS.check_switch(capture(EMPTY), capture(EMPTY, offset=40), BASE_VALUES)
    assert ok is True
    assert detail == {"sem_differ": 0, "inst_differ": 0, "depth_differ": 0, "max_depth_change_m": 0.0,
                      "raw_inst_differ": 18}                 # every raw id but the background's moved by 40


def test_check_switch_fails_on_a_leaked_part_or_a_depth_change():
    leaked = capture(EMPTY[:1] + [(np.s_[2:4, 0:2], "prop", PROP0, 3.0), (np.s_[2:4, 2:], "ground", GROUND, 7.0)])
    ok, detail = PS.check_switch(capture(EMPTY), leaked, {**BASE_VALUES, PROP0: 3})
    assert ok is False and detail["sem_differ"] == 4 and detail["inst_differ"] == 4 and detail["depth_differ"] == 4
    assert detail["max_depth_change_m"] == 4.0
    moved = capture(EMPTY)
    moved["depth"][0, 0] = np.nextafter(np.float32(5.0), np.float32(9.0))
    ok, detail = PS.check_switch(capture(EMPTY), moved, BASE_VALUES)
    assert ok is False and (detail["sem_differ"], detail["inst_differ"], detail["depth_differ"]) == (0, 0, 1)


def test_check_switch_fails_on_a_path_outside_path_value():
    ok, detail = PS.check_switch(capture(EMPTY), capture(EMPTY), {GROUND: 0})
    assert ok is False and "is not a prim path of the manifest's path_value" in detail["refusal"]


def test_check_paths():
    ok, detail = PS.check_paths([(EMPTY_KEY, capture(EMPTY), BASE_VALUES),
                                 (PARTS_KEY, capture(PARTS), {**BASE_VALUES, **PARTS_VALUES})])
    assert ok is True
    assert detail == {EMPTY_KEY: {"paths": 2, "missing": []}, PARTS_KEY: {"paths": 4, "missing": []}}
    ok, detail = PS.check_paths([(EMPTY_KEY, capture(EMPTY), BASE_VALUES), (PARTS_KEY, capture(PARTS), BASE_VALUES)])
    assert ok is False and detail[PARTS_KEY]["missing"] == [PANEL1, PROP0]


def test_check_timing():
    rows = [open_record(), open_record(key=PARTS_KEY, draw=PARTS_DRAW, open_s=3.0), open_record()]
    ok, detail = PS.check_timing(rows)
    assert ok is True and detail["opens"][1] == {"key": PARTS_KEY, "draw": PARTS_DRAW, "open_s": 3.0,
                                                 "first_capture_s": 2.5}
    del rows[2]["first_capture_s"]
    assert PS.check_timing(rows)[0] is False and PS.check_timing(rows[:2])[0] is False


# the session flow with stand-ins (render_frames.open_draw, which the probe shares with the renders, releases the
# earlier open's render product before it opens the next stage; test_render_frames.py tests the release itself)

class Product:
    def __init__(self, log, n):
        self.log, self.path = log, f"/Render/RP_{n}"

    def destroy(self):
        self.log.append(("destroy", self.path))


class Annotator:
    def __init__(self, log, role):
        self.log, self.role = log, role

    def detach(self, render_products=None):
        self.log.append(("detach", self.role, [rp.path for rp in render_products]))


class App:
    def __init__(self, log):
        self.log = log

    def update(self):
        self.log.append("update")

    def reset_render_settings(self):
        self.log.append("reset")


def stand_ins(monkeypatch, plan, log, captures, refuse_at=None):
    """Stand-ins for the Kit side of run(): open_scene logs ("open", draw) and gives a stage whose root layer
    sublayers the plan's base USD; the camera, the pose and the settings are logged; attach_annotators gives a new
    Product per open and four Annotators; capture returns captures[i] at the i-th open (warm-ups included) and logs
    "capture"; checked_settings gives READING, or raises a Refusal with the key at the open numbered refuse_at;
    check_places passes."""
    opened = []
    base = plan["draws"][EMPTY_DRAW]["manifest"]["base"]["usd"]

    def open_scene(path, scene_id):
        draw = next(d for d, entry in plan["draws"].items() if entry["manifest"]["usd"] == path)
        assert scene_id == P.SCENE_ID
        opened.append(draw)
        log.append(("open", draw))
        layer = types.SimpleNamespace(subLayerPaths=[base])
        return types.SimpleNamespace(GetRootLayer=lambda: layer)

    def attach(camera_path, resolution):
        assert (camera_path, resolution) == (RF.CAMERA_PATH, RF.RESOLUTION)
        log.append("attach")
        return Product(log, len(opened)), {role: Annotator(log, role) for role in ("rgba", "sem", "inst", "depth")}

    def checked_settings(render_product, key):
        log.append(("settings", key))
        if len(opened) == refuse_at:
            raise A.Refusal("render product /Render/RP: post anti-aliasing is on", key)
        return copy.deepcopy(READING)

    monkeypatch.setattr(RF, "open_scene", open_scene)
    monkeypatch.setattr(A, "effective_render_settings", lambda: dict(AFTER_RESET))
    monkeypatch.setattr(A, "make_camera", lambda stage, path: log.append(("camera", path)) or "cam")
    monkeypatch.setattr(RF, "pose_camera", lambda cam, record: log.append(("pose", record["key"])))
    monkeypatch.setattr(A, "attach_annotators", attach)
    monkeypatch.setattr(A, "capture", lambda annotators, rt_subframes=1: log.append("capture") or
                        copy.deepcopy(captures[len(opened) - 1]))
    monkeypatch.setattr(RF, "checked_settings", checked_settings)
    monkeypatch.setattr(SC, "check_places", lambda before: (True, {"kit_folders": {"logs": "D:/isaac/kit/logs"},
                                                                    "sizes_before": before["sizes"]}))


PLACES = {"sizes": {"D:/isaac/kit": 10}, "skipped": {"D:/isaac/kit": 0}}
OPEN_STEPS = ["update", "reset", ("camera", RF.CAMERA_PATH)]


def one_open(draw, key):
    """The log of one open: the stage, the settings, the camera, the attach, the warm-ups and the checked capture."""
    return ([("open", draw)] + OPEN_STEPS + [("pose", key), "attach"] + ["capture"] * RF.WARM_UP_CAPTURES
            + [("settings", key), "capture"])


def released(n):
    return [("detach", role, [f"/Render/RP_{n}"]) for role in ("rgba", "sem", "inst", "depth")] + [
        ("destroy", f"/Render/RP_{n}")]


def read_report(plan):
    with open(os.path.join(plan["folder"], "report.json"), encoding="utf-8") as f:
        return json.load(f)


def test_run_switches_stages_and_writes_the_report(plan, monkeypatch, capsys):
    log = []
    stand_ins(monkeypatch, plan, log, [capture(EMPTY), capture(PARTS), capture(EMPTY, offset=40)])
    PS.run(App(log), plan, PLACES, time.perf_counter())
    assert log == (one_open(EMPTY_DRAW, EMPTY_KEY) + released(1) + one_open(PARTS_DRAW, PARTS_KEY) + released(2)
                   + one_open(EMPTY_DRAW, EMPTY_KEY))
    report = read_report(plan)
    assert report["pass"] is True and report["stopped"] is None
    assert [(n, check["title"], check["pass"]) for n, check in report["checks"].items()] == [
        ("1", "open", True), ("2", "parts", True), ("3", "hidden", True), ("4", "switch", True), ("5", "paths", True),
        ("6", "timing", True), ("7", "folders", True)]
    assert report["checks"]["7"]["sizes_before"] == PLACES["sizes"]
    assert [(o["key"], o["draw"], o["render_product"]) for o in report["opens"]] == [
        (EMPTY_KEY, EMPTY_DRAW, "/Render/RP_1"), (PARTS_KEY, PARTS_DRAW, "/Render/RP_2"),
        (EMPTY_KEY, EMPTY_DRAW, "/Render/RP_3")]
    assert [len(o["warm_up_s"]) for o in report["opens"]] == [RF.WARM_UP_CAPTURES] * 3
    assert ["release_s" in o for o in report["opens"]] == [False, True, True]     # each open after the first
    assert report["opens"][1]["capture"] == {"class_pixels": {"ground": 8, "column": 6, "panel": 4, "prop": 4,
                                                              "sky": 2},
                                             "refusal": None, "instance_paths": 4, "part_paths": 2}
    assert report["sequence"] == [{"key": k, "draw": d} for k, d in PS.SEQUENCE]
    assert report["code"] == plan["code"] and report["inputs"] == plan["inputs"]
    assert report["versions"]["isaacsim"] == ISAAC["version"] and report["versions"]["isaac_build"] == ISAAC["build"]
    assert set(report["versions"]) == {"python", "numpy", "cv2", "usd", "isaacsim", "isaac_build"}
    out = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in out if line.startswith("CHECK")] == [
        "CHECK 1 PASS open", "CHECK 2 PASS parts", "CHECK 3 PASS hidden", "CHECK 4 PASS switch", "CHECK 5 PASS paths",
        "CHECK 6 PASS timing", "CHECK 7 PASS folders"]
    assert out[-2] == f"wrote {plan['folder']}/report.json" and out[-1] == "PROBE PASS"


def test_run_reports_a_failed_check_and_stops_with_its_number(plan, monkeypatch, capsys):
    log = []
    leaked = capture(EMPTY[:1] + [(np.s_[2:4, 0:2], "prop", PROP0, 3.0), (np.s_[2:4, 2:], "ground", GROUND, 7.0)])
    stand_ins(monkeypatch, plan, log, [capture(EMPTY), capture(PARTS), leaked])
    with pytest.raises(A.Refusal) as stop:
        PS.run(App(log), plan, PLACES, time.perf_counter())
    assert stop.value.key is None and stop.value.reason == (
        f"check 4 failed; the checks are in {plan['folder']}/report.json")
    report = read_report(plan)
    assert report["pass"] is False and [n for n, c in report["checks"].items() if not c["pass"]] == ["4"]
    assert "CHECK 4 FAIL switch" in capsys.readouterr().out


def test_run_records_a_refusal_as_a_fail_and_stops_with_it(plan, monkeypatch):
    log = []
    stand_ins(monkeypatch, plan, log, [capture(EMPTY), capture(PARTS), capture(EMPTY)], refuse_at=2)
    with pytest.raises(A.Refusal) as stop:
        PS.run(App(log), plan, PLACES, time.perf_counter())
    assert stop.value.key == PARTS_KEY and "post anti-aliasing is on" in stop.value.reason
    assert log[-1] == ("settings", PARTS_KEY) and log.count("attach") == 2           # no third open
    report = read_report(plan)
    assert report["pass"] is False
    assert report["stopped"] == {"key": PARTS_KEY, "reason": "render product /Render/RP: post anti-aliasing is on"}
    assert [n for n, c in report["checks"].items() if c["pass"]] == ["7"]
    assert any("the probe stopped here" in f for f in report["checks"]["1"]["failures"][1])
    assert all(report["checks"][n] == {"title": PS.TITLES[int(n)], "pass": False, "reached": False}
               for n in ("2", "3", "4", "5"))


def test_run_never_reuses_a_run_folder(plan, monkeypatch):
    os.makedirs(plan["folder"])                       # made after load_plan chose it
    stand_ins(monkeypatch, plan, [], [capture(EMPTY), capture(PARTS), capture(EMPTY)])
    with pytest.raises(FileExistsError, match="states_run_1"):
        PS.run(App([]), plan, PLACES, time.perf_counter())
    assert os.listdir(plan["folder"]) == []
