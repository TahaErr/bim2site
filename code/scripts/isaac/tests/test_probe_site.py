"""M3 Task 13: the site content probe, its stage of material plates (site_probe_stage.py, project environment) and the
Isaac script's engine-free parts (probe_site.py): the predictions, the import rule and the report on a failure."""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest
from pxr import Usd, UsdShade

import camera
import isaac_app as A
import look
import pbr
import render_frames as RF
import site_probe_stage as SPS
from conftest import ISAAC_DIR, import_closure, keep_temp_settings, write_pbr_sets

# the Global Constraints' list: what an Isaac script never imports at module level
ENGINE = ("isaacsim", "carb", "omni", "pxr", "labels", "encode", "inset", "scene_usd", "draw_usd", "states", "parts",
          "meshes", "look", "clutter", "site_extra", "shapes", "site_models", "figures", "pbr", "pbr_bake", "site_usd")


def test_probe_site_imports():
    # importing probe_site loads none of Global Constraints' list
    code = ("import sys; sys.path.insert(0, %r); import probe_site; "
            "print(','.join(sorted(m for m in %r if m in sys.modules)))" % (ISAAC_DIR, ENGINE))
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == ""


def test_plate_prediction():
    # the numbers on a white and a grey plate at elevations 30 and 60 deg: sun_intensity x sun_colour x albedo / pi,
    # and the absolute floor on a zero channel (0.005 x sun_intensity / pi)
    import probe_site
    for el in (30.0, 60.0):
        for albedo in ((1.0, 1.0, 1.0), (0.5, 0.25, 0.0)):
            got = probe_site.plate_prediction(albedo, el)
            expect = [look.sun_intensity(el) * look.sun_colour(el)[k] * albedo[k] / math.pi for k in range(3)]
            assert got == pytest.approx(expect, rel=1e-12)
        floor = 0.005 * look.sun_intensity(el) / math.pi
        assert probe_site.plate_floor(el) == pytest.approx(floor, rel=1e-12)
        assert probe_site.plate_ok((0.4 * floor, 1.0, 1.0), (0.0, 1.04, 0.96), el)
        assert not probe_site.plate_ok((1.6 * floor, 1.0, 1.0), (0.0, 1.0, 1.0), el)
        assert not probe_site.plate_ok((0.0, 1.0, 1.0), (0.0, 1.06, 1.0), el)


def test_surface_prediction():
    # a white plate of roughness 1.0 and a grey one of roughness 0.3 against a hand computation: the sun on the
    # plate's normal, the camera 40 deg off it; the Lambert term under the exponent-5 curve from F0 to 1 at the half
    # vector, and the GGX-Smith lobe with alpha = roughness^2
    import probe_site
    el, view = 60.0, 40.0
    e = [look.sun_intensity(el) * c for c in look.sun_colour(el)]
    for albedo, roughness, ior in (((1.0, 1.0, 1.0), 1.0, 1.5), ((0.5, 0.5, 0.5), 0.3, 1.4)):
        f0 = ((1 - ior) / (1 + ior)) ** 2
        ch = math.cos(math.radians(view / 2))               # cos of the half vector's angle to the light (and normal)
        f = f0 + (1 - f0) * (1 - ch) ** 5
        a2 = roughness ** 4
        d = a2 / (math.pi * (ch * ch * (a2 - 1) + 1) ** 2)
        cv = math.cos(math.radians(view))
        g = 2 * cv / (cv + math.sqrt(a2 + (1 - a2) * cv * cv))     # the light's own G1 is 1 on the normal
        spec = f * d * g / (4 * cv)
        got = probe_site.surface_prediction(albedo, roughness, ior, el, view)
        for k in range(3):
            assert got["diffuse"][k] == pytest.approx(e[k] * (1 - f) * albedo[k] / math.pi, rel=1e-12)
            assert got["specular"][k] == pytest.approx(e[k] * spec, rel=1e-12)
            assert got["total"][k] == pytest.approx(got["diffuse"][k] + got["specular"][k], rel=1e-12)


@pytest.fixture(scope="module")
def probe_stage(tmp_path_factory):
    root = tmp_path_factory.mktemp("probe")
    return SPS.write_probe_stage(str(root / "site_stage"), write_pbr_sets(root / "pbr", full=True))


def test_site_probe_stage_twins(probe_stage):
    # each plate and its twin read the same colour map; the twin's surface has useSpecularWorkflow 1, specularColor 0
    # and roughness 1; the realistic plate's material is define_pbr's with the record's v0 maps
    stage = Usd.Stage.Open(probe_stage["usd"])
    assert [p["record"] for p in probe_stage["plates"]] == list(SPS.RECORDS)
    for plate in probe_stage["plates"]:
        real = UsdShade.Material(stage.GetPrimAtPath(plate["material"]))
        twin = UsdShade.Material(stage.GetPrimAtPath(plate["twin_material"]))
        colour = [UsdShade.Shader(stage.GetPrimAtPath(f"{m}/Colour")).GetInput("file").Get().path
                  for m in (plate["material"], plate["twin_material"])]
        assert colour[0] == colour[1] == plate["colour_map"]
        surface = twin.ComputeSurfaceSource()[0]
        assert surface.GetInput("useSpecularWorkflow").Get() == 1 and surface.GetInput("roughness").Get() == 1.0
        assert tuple(surface.GetInput("specularColor").Get()) == (0.0, 0.0, 0.0)
        assert real.ComputeSurfaceSource()[0].GetInput("ior").Get() == pytest.approx(pbr.RECORDS[plate["record"]].ior)
        for path in (plate["path"], plate["twin_path"]):
            prim = stage.GetPrimAtPath(path)
            assert prim and prim.GetAttribute("semantics:labels:class").Get() == ["slab"]
        assert 30.0 <= plate["view"]["off_mirror_deg"] <= 45.0
    world = stage.GetPrimAtPath("/World")
    assert world.GetAttribute("cmp:sceneId").Get() == SPS.SCENE_ID
    assert stage.GetPrimAtPath("/World/Lights/Sun") and not stage.GetPrimAtPath("/World/Lights/Sky")


def test_site_probe_stage_refuses_existing_out(tmp_path):
    out = tmp_path / "site_stage"
    out.mkdir()
    with pytest.raises(SystemExit) as stop:
        SPS.main(["--out", str(out), "--pbr", str(tmp_path / "pbr.json")])
    assert "rename" in str(stop.value) and os.listdir(out) == []


def test_site_probe_stage_views(probe_stage):
    # a plate shows whole tiles of its colour map and reaches 2 m; at its view the camera lies 40 deg off the normal
    # and the plate's four corners, and its twin's at the twin's view, lie inside the image
    lens = camera.usd_lens()
    for plate in probe_stage["plates"]:
        size, tile = plate["size_m"], plate["tile_m"]
        assert size >= SPS.MIN_PLATE_M and abs(size / tile - round(size / tile)) < 1e-9
        views = ((plate["centre"], plate["view"]["pose"]), (plate["twin_centre"], plate["view"]["twin_pose"]))
        for centre, pose in views:
            h = size / 2
            corners = np.array([(centre[0] + sx * h, centre[1] + sy * h, 0.0) for sx in (-1, 1) for sy in (-1, 1)])
            uv = camera.project_usd(camera.usd_camera_matrix(pose), lens, corners)
            assert ((uv[:, 0] > 0) & (uv[:, 0] < 1920) & (uv[:, 1] > 0) & (uv[:, 1] < 1080)).all()
            position = np.array([pose["x"], pose["y"], pose["z"]]) - np.array([centre[0], centre[1], 0.0])
            angle = math.degrees(math.acos(position[2] / np.linalg.norm(position)))
            assert angle == pytest.approx(plate["view"]["off_mirror_deg"], abs=1e-9)


def test_code_files_cover_the_imports():
    import probe_site
    for module, files in (("site_probe_stage.py", SPS.CODE_FILES), ("probe_site.py", probe_site.CODE_FILES)):
        assert len(set(files)) == len(files) and set(files) == import_closure(module)


def encoded_image(inst, sem, depth):
    return {"inst": np.asarray(inst, np.uint16), "sem": np.asarray(sem, np.uint8),
            "depth": np.asarray(depth, np.float32)}


SWITCH_BASE = [[0, 5, 5, 9], [0, 5, 7, 9], [3, 3, 7, 9], [3, 3, 3, 3]]
SWITCH_OFF = [[0, 3, 3, 9], [0, 3, 3, 9], [3, 3, 3, 9], [3, 3, 3, 3]]


def switch_pair(off_inst=SWITCH_OFF):
    code = {0: 255, 3: 2, 5: 11, 7: 11, 9: 3, 11: 11}
    base = encoded_image(SWITCH_BASE, [[code[v] for v in row] for row in SWITCH_BASE],
                         [[5.0 if v in (5, 7) else 8.0 for v in row] for row in SWITCH_BASE])
    off = encoded_image(off_inst, [[code[v] for v in row] for row in off_inst], [[8.0] * 4] * 4)
    return base, off


def test_switch_findings():
    # a kind's values leave the image when it is switched off, and every pixel that showed none of them keeps its
    # class, value and depth
    import probe_site
    base, off = switch_pair()
    found = probe_site.switch_findings(base, off, {5, 7, 11})
    assert (found["shown"], found["removed"], found["left"], found["pixels"]) == ([5, 7], [5, 7], [], 5)
    assert (found["sem_differ"], found["inst_differ"], found["depth_differ"]) == (0, 0, 0)
    assert found["tested"] and found["pass"]
    changed = [row[:] for row in SWITCH_OFF]
    changed[3][3] = 9                                   # a pixel that showed no item of the kind changes
    assert not probe_site.switch_findings(*switch_pair(changed), {5, 7, 11})["pass"]
    stays = [row[:] for row in SWITCH_OFF]
    stays[1][2] = 7                                     # an item of the kind is still seen
    found = probe_site.switch_findings(*switch_pair(stays), {5, 7, 11})
    assert found["left"] == [7] and not found["pass"]
    behind = [row[:] for row in SWITCH_OFF]
    behind[0][1] = 11                                   # another item of the kind, hidden in base, shows when it is off
    found = probe_site.switch_findings(*switch_pair(behind), {5, 7, 11})
    assert found["removed"] == found["shown"] == [5, 7] and found["left"] == [11] and not found["pass"]
    unseen = probe_site.switch_findings(base, base, {11})       # a kind with no pixel: nothing may change
    assert not unseen["tested"] and unseen["pass"] and unseen["shown"] == []


def test_slab_top_mask():
    # a camera 1.6 m up looking along +x and 30 deg down at a slab (value 7) whose top z = 0 begins at x = 3, where its
    # side face drops to the ground z = -0.25 (value 8): the slab's top pixels count (their normal, from the depth of
    # the pixel and its right and lower neighbours, is vertical, and they lie below the camera); its side face below the
    # camera, the ground, another value and a pixel with no depth do not
    import encode
    import probe_site
    pose = {"x": 0.0, "y": 0.0, "z": 1.6, "yaw_deg": 0.0, "pitch_deg": 30.0, "roll_deg": 0.0}
    rows, cols = np.indices((1080, 1920))
    d = encode.pixel_directions(pose, rows.ravel(), cols.ravel()).reshape(1080, 1920, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_top = np.where(d[..., 2] < 0, -1.6 / d[..., 2], np.inf)           # depth along the optical axis
        t_top = np.where(t_top * d[..., 0] >= 3.0, t_top, np.inf)
        t_side = np.where(d[..., 0] > 0, 3.0 / d[..., 0], np.inf)
        z_side = 1.6 + t_side * d[..., 2]
        t_side = np.where((z_side >= -0.25) & (z_side <= 0.0), t_side, np.inf)
        t_ground = np.where(d[..., 2] < 0, -1.85 / d[..., 2], np.inf)
    depth = np.minimum(np.minimum(t_top, t_side), t_ground).astype(np.float32)
    on_top, on_side = (t_top <= t_side) & np.isfinite(t_top), (t_side < t_top) & np.isfinite(t_side)
    inst = np.where(on_top | on_side, 7, 8).astype(np.uint16)
    depth[1000:, 1900:] = np.inf
    top = probe_site.slab_top_mask(inst, depth, pose, {7})
    on_top &= np.isfinite(depth)
    interior = np.zeros_like(on_top)
    interior[:-1, :-1] = on_top[:-1, :-1] & on_top[:-1, 1:] & on_top[1:, :-1]
    assert on_side.sum() > 50_000 and (t_side[on_side] * d[on_side][:, 2] < 0).all()       # a side face below
    assert top[interior].all() and not (top & ~on_top).any()
    assert not probe_site.slab_top_mask(inst, depth, pose, {9}).any()
    below = probe_site.below_camera(inst, depth, pose, {7})                 # the side face too, for the record
    assert below[on_side & np.isfinite(depth)].all() and below[interior].all()


def test_difference_detail():
    # check 8's record of where M3 differs from M2: the class and value pairs, the pixels on slabs and on their tops,
    # the largest depth change and the depths that are not finite on one side; it decides nothing
    import probe_site
    m2 = encoded_image([[128, 128, 5], [128, 7, 0]], [[1, 1, 3], [1, 4, 255]], [[4.0, 4.0, 3.0], [5.0, 6.0, np.inf]])
    m3 = {part: array.copy() for part, array in m2.items()}
    m3["sem"][0, 1] = 255
    m3["inst"][0, 2] = 6
    m3["depth"][1, 0] = 5.25
    m3["depth"][1, 2] = 7.0
    top = np.zeros((2, 3), bool)
    top[0, 1] = True
    found = probe_site.difference_detail(m3, m2, np.ones((2, 3), bool), {128}, top)
    assert found == {"pixels": 4, "sem_pairs": [[1, 255, 1]], "inst_pairs": [[5, 6, 1]], "on_slabs": 2,
                     "on_slab_tops": 1, "depth_max_abs": 0.25, "depth_not_finite": 1}
    keep = np.ones((2, 3), bool)
    keep[0, 1] = False                                  # a pixel left out (a site item) is not counted
    assert probe_site.difference_detail(m3, m2, keep, {128}, top)["on_slab_tops"] == 0
    assert probe_site.difference_detail(m2, m2, None, {128}, top) == {
        "pixels": 0, "sem_pairs": [], "inst_pairs": [], "on_slabs": 0, "on_slab_tops": 0, "depth_max_abs": None,
        "depth_not_finite": 0}


def test_hdr_changed():
    import probe_site
    hdr = np.ones((4, 4, 4), np.float16)
    other = hdr.copy()
    other[:2, :, :3] = 2.0
    mask = np.zeros((4, 4), bool)
    mask[:2, :2] = True
    assert probe_site.hdr_changed(other, hdr, mask) == {"pixels": 4, "outside": 4, "changed": True}
    assert probe_site.hdr_changed(other, hdr, ~mask)["changed"] is True
    quiet = np.zeros((4, 4), bool)
    quiet[2:, :] = True
    assert probe_site.hdr_changed(other, hdr, quiet) == {"pixels": 8, "outside": 0, "changed": False}
    assert probe_site.hdr_changed(other, hdr, np.zeros((4, 4), bool)) == {"pixels": 0, "outside": 0, "changed": None}


def test_carry_findings():
    # M3 against M2 on every pixel where M3 shows no site item; a site item hides what M2 shows there
    import probe_site
    m2 = encoded_image([[1, 1], [2, 0]], [[3, 3], [2, 255]], [[4.0, 4.0], [6.0, np.inf]])
    m3 = encoded_image([[1, 935], [2, 0]], [[3, 11], [2, 255]], [[4.0, 2.5], [6.0, np.inf]])
    found = probe_site.carry_findings(m3, m2, {935, 936})
    assert found == {"site_pixels": 1, "compared": 3, "sem_differ": 0, "inst_differ": 0, "depth_differ": 0,
                     "pass": True}
    m3["depth"][1, 0] = np.nextafter(np.float32(6.0), np.float32(7.0))
    found = probe_site.carry_findings(m3, m2, {935, 936})
    assert found["depth_differ"] == 1 and not found["pass"]


def test_instance_findings():
    # every named path in path_value, a site mesh with its item's value, each site pixel of its item's class
    import probe_site
    entry = {"path_value": {"/World/Building/Storey_0/E0001": 2, "/World/Site/Browser/bucket/Item_00935/a_v0": 936,
                            "/World/Site/Browser/bucket/Item_00935/b_v0": 936},
             "mesh_value": {"/World/Site/Browser/bucket/Item_00935/a_v0": 936,
                            "/World/Site/Browser/bucket/Item_00935/b_v0": 936},
             "site_class": {936: "material"}}
    ids = np.array([[0, 1], [2, 3]], np.uint32)
    cap = {"inst": (ids, {"0": "BACKGROUND", "1": "/World/Building/Storey_0/E0001",
                          "2": "/World/Site/Browser/bucket/Item_00935/a_v0",
                          "3": "/World/Site/Browser/bucket/Item_00935/b_v0"}),
           "sem": (ids, {"0": {"class": "BACKGROUND"}, "1": {"class": "column"}, "2": {"class": "material"},
                         "3": {"class": "material"}}),
           "depth": np.ones((2, 2), np.float32)}
    found = probe_site.instance_findings(cap, probe_site.encoded(cap, entry["path_value"]), entry)
    assert (found["missing"], found["unlisted"], found["wrong_value"], found["class_mismatch"]) == ([], [], [], 0)
    assert found["site_paths"] == 2 and found["paths"] == 3 and found["refusal"] is None
    cap["sem"][1]["3"] = {"class": "worker"}
    cap["inst"][1]["1"] = "/World/Building/Storey_0/E0002"
    found = probe_site.instance_findings(cap, probe_site.encoded(cap, entry["path_value"]), entry)
    assert found["missing"] == ["/World/Building/Storey_0/E0002"] and found["refusal"] is not None
    found = probe_site.instance_findings(cap, probe_site.encoded(cap, {**entry["path_value"],
                                                                     "/World/Building/Storey_0/E0002": 3}), entry)
    assert found["class_mismatch"] == 1


def test_parse_smi():
    import probe_site
    gpu = "11264, 16376\n"
    apps = "1234, C:\\isaac\\env\\python.exe, 5000\n4321, other.exe, 300\n"
    assert probe_site.parse_smi(gpu, apps, 1234) == {"used_mib": 11264, "total_mib": 16376, "free_mib": 5112,
                                                     "process_mib": 5000}
    assert probe_site.parse_smi(gpu, apps, 99)["process_mib"] is None
    assert probe_site.parse_smi(gpu, "1234, python.exe, [N/A]\n", 1234)["process_mib"] is None


def test_check_switches_rule():
    # a kind with no pixel at any pose is not tested and does not fail the check; the check needs one tested kind
    import probe_site
    plan = {"draws": {probe_site.SWITCH_DRAW: {"kinds": {"cone": [1000], "ladder": [1001]}}}}

    def row(kind, tested, passed=True):
        return {"key": "k", "kind": kind, "findings": {"tested": tested, "pass": passed}, "repeat": None,
                "base_repeat": None, "readback": "invisible", "restored": "inherited"}
    state = {"reached": {probe_site.SWITCH_DRAW}, "switches": [row("cone", True), row("ladder", False)]}
    passed, detail = probe_site.check_switches(plan, state)
    assert passed and detail["not_tested"] == ["ladder"]
    state["switches"] = [row("cone", False), row("ladder", False)]
    assert not probe_site.check_switches(plan, state)[0]
    state["switches"] = [row("cone", True, passed=False), row("ladder", False)]
    assert not probe_site.check_switches(plan, state)[0]
    state["switches"] = [row("cone", True)]                 # a kind that was never switched
    assert not probe_site.check_switches(plan, state)[0]
    passed, detail = probe_site.check_switches(plan, {"reached": set(), "switches": []})   # the stage not reached
    assert not passed and detail["reached"] is False


def test_run_folder_counts_up(tmp_path):
    import probe_site
    root = tmp_path / "probe"
    assert probe_site.run_folder(str(root)) == f"{root}/site_run_1"
    for name in ("site_run_1", "site_run_3.20261208-1200", "look_run_7"):
        (root / name).mkdir(parents=True)
    assert probe_site.run_folder(str(root)) == f"{root}/site_run_4"


def test_probe_report_on_failure(tmp_path, monkeypatch, capsys):
    # a failing stand-in check is written to report.json as FAIL and the session ends with exit code 1
    import probe_site
    keep_temp_settings(monkeypatch)
    ended = []
    monkeypatch.setattr(A, "start", lambda config=None: "app")
    monkeypatch.setattr(A, "finish", lambda app, updates=5, exit_code=0: ended.append(exit_code))
    monkeypatch.setattr(RF, "versions", lambda isaac: {"isaacsim": isaac["version"]})
    monkeypatch.setattr(probe_site, "session", lambda app, plan, state: state["reached"].add("stand-in"))
    checks = {n: (lambda plan, state, n=n: (True, {"stand_in": n})) for n in probe_site.TITLES}
    checks[3] = lambda plan, state: (False, {"stand_in": "failing"})
    monkeypatch.setattr(probe_site, "CHECKS", checks)
    folder = str(tmp_path / "site_run_1")
    probe_site.make_run_folder(folder)
    plan = {"folder": folder, "inputs": {"frames.json": {"path": "f", "sha256": "0"}}, "code": {"probe_site.py": "0"},
            "isaac": {"version": "6.2.0.0", "build": "b"}, "rgb": {"option": "pathtracing", "rt_subframes": 1},
            "heaviest": None}
    code = A.run_session(lambda app: probe_site.run(app, plan, time.perf_counter()))
    assert code == 1 and ended == [1]
    with open(os.path.join(folder, "report.json"), encoding="utf-8") as f:
        report = json.load(f)
    assert report["pass"] is False and report["checks"]["3"] == {"title": probe_site.TITLES[3], "pass": False,
                                                                 "stand_in": "failing"}
    assert all(report["checks"][str(n)]["pass"] for n in probe_site.TITLES if n != 3)
    out = capsys.readouterr().out
    assert "CHECK 3 FAIL switches" in out and "STOP: check 3 failed" in out and "PROBE PASS" not in out


def test_gpu_memory_never_raises(monkeypatch):
    # nvidia-smi's reading is recorded only: a missing program, a reader that loses its output or a parse error gives
    # {"error": ...}, never an exception that would stop the session
    import types
    import probe_site
    outputs = {"--query-gpu=memory.used,memory.total": "11264, 16376\n",
               "--query-compute-apps=pid,process_name,used_memory": f"{os.getpid()}, python.exe, 900\n"}
    calls = []

    def run(command, **kw):
        calls.append(kw)
        return types.SimpleNamespace(stdout=outputs[command[1]], returncode=0)
    monkeypatch.setattr(probe_site.subprocess, "run", run)
    found = probe_site.gpu_memory()
    assert (found["used_mib"], found["free_mib"], found["process_mib"]) == (11264, 5112, 900) and "at_s" in found
    assert all(kw.get("errors") == "replace" and kw.get("timeout") for kw in calls)
    monkeypatch.setattr(probe_site.subprocess, "run", lambda command, **kw: types.SimpleNamespace(stdout=None))
    assert "error" in probe_site.gpu_memory()
    monkeypatch.setattr(probe_site.subprocess, "run", lambda command, **kw: (_ for _ in ()).throw(OSError("gone")))
    assert probe_site.gpu_memory() == {"error": "OSError: gone"}
    assert probe_site.parse_smi("inf, 16376", "", 1)["used_mib"] is None


def good_open(name):
    layers = ["D:/s/site.usdc", "D:/b/scene.usdc"]
    return {"name": name, "sha256": {"stage": "a"}, "manifest_sha256": {"stage": "a"}, "opened": True,
            "sublayers": layers, "sublayers_expected": list(layers), "after_reset": {"/rtx/post/aa/op": 0},
            "new_render_product": True, "open_done": True}


def stand_in_plan(folder):
    return {"folder": folder, "inputs": {}, "code": {}, "isaac": {"version": "6.2.0.0", "build": "b"},
            "rgb": {"option": "pathtracing", "rt_subframes": 1}, "heaviest": "full/c040_d02", "draws": {}}


def test_stop_after_the_opens_keeps_check_1(tmp_path, monkeypatch):
    # a refusal in the shots after every stage opened is the report's "stopped" and fails the checks not reached, but
    # not check 1; a refusal while a stage is still opening fails check 1 at that stage
    import probe_site
    monkeypatch.setattr(RF, "versions", lambda isaac: {})

    def session(app, plan, state, finished=True):
        state["opens"].extend(good_open(name) for name in probe_site.OPENS)
        if not finished:
            del state["opens"][-1]["open_done"]
        raise A.Refusal("the camera did not reach the pose", "c040_f0012")
    for finished, folder in ((True, "site_run_1"), (False, "site_run_2")):
        monkeypatch.setattr(probe_site, "session", lambda app, plan, state: session(app, plan, state, finished))
        probe_site.make_run_folder(str(tmp_path / folder))
        with pytest.raises(A.Refusal, match="did not reach"):
            probe_site.run(None, stand_in_plan(str(tmp_path / folder)), time.perf_counter())
        with open(tmp_path / folder / "report.json", encoding="utf-8") as f:
            report = json.load(f)
        assert report["stopped"]["reason"] == "the camera did not reach the pose"
        assert report["checks"]["1"]["pass"] is finished and report["checks"]["3"]["reached"] is False
        last = report["opens"][-1]
        assert ("refusal_after_open" in last) is finished and ("refusal" in last) is not finished


def test_save_progress(tmp_path, capsys):
    # the state so far goes to progress_<step>_<label>.json in the run folder, never over an existing file
    import probe_site
    folder = tmp_path / "site_run_1"
    probe_site.make_run_folder(str(folder))
    state = probe_site.new_state()
    state["reached"].add("carryover/c052_d09")
    state["log"].extend([{"x": 1}, {"x": 2}])
    state["products"].append(object())
    state["instances"].append({"name": "carryover/c052_d09", "key": "c052_f0045", "missing": [], "x": float("nan")})
    plan = {"folder": str(folder)}
    probe_site.save_progress(plan, state, 1, "carryover-c052_d09")
    path = folder / "progress_1_carryover-c052_d09.json"
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["reached"] == ["carryover/c052_d09"] and saved["label_readings"] == 2
    assert "products" not in saved and "log" not in saved and saved["instances"][0]["x"] == "nan"
    before = path.read_bytes()
    probe_site.save_progress(plan, state, 1, "carryover-c052_d09")       # exists: a line, no overwrite, no error
    assert path.read_bytes() == before and "progress 1 not written" in capsys.readouterr().out


def test_late_reading(monkeypatch):
    # record only: LATE_CAPTURES more captures of both products, then one checked capture compared with the shot's HDR
    import probe_site
    calls = []
    hdr = np.ones((4, 4, 4), np.float16)
    later = hdr.copy()
    later[0, 0, :3] = 3.0
    monkeypatch.setattr(RF, "capture_both", lambda opened, rgb: calls.append("both"))
    monkeypatch.setattr(RF, "checked_capture", lambda opened, rgb, key, usd: (
        calls.append(("checked", key, usd)) or ({"hdr": later}, {"before_capture": {"render_product": {"op": 1}}})))
    state = probe_site.new_state()
    found = probe_site.late_reading({}, {}, "c000_f0030", state, hdr)
    assert calls == ["both"] * probe_site.LATE_CAPTURES + [("checked", "c000_f0030", "inset")]
    assert found == {"captures": probe_site.LATE_CAPTURES + 1, "hdr_close": False, "outside": 1}
    assert state["log"] == [{"op": 1}]


def fake_entry(name, frames=2):
    variant, draw = name.split("/")
    stage = {"usd": f"D:/x/{name}/stage.usdc", "usd_sha256": "s",
             "base": {"usd": "D:/x/base.usdc", "usd_sha256": "b", "manifest": "D:/x/base.json", "manifest_sha256": "m"},
             "site": {"usd": f"D:/x/{name}/site.usdc", "usd_sha256": "t", "manifest": "D:/x/site.json",
                      "manifest_sha256": "u"}}
    return {"name": name, "variant": variant, "draw": draw, "manifest": stage, "path_value": {}, "site_values": [9],
            "kinds": {"cone": [9]}, "frames": [{"key": f"{draw}_f{k}", "pose": {}} for k in range(frames)]}


def stand_in_session(monkeypatch, tmp_path, live_look):
    """probe_site.session with stand-ins for everything that needs Isaac; returns (plan, state, calls)."""
    import probe_site
    calls = []
    folder = tmp_path / "site_run_1"
    probe_site.make_run_folder(str(folder))
    plan = {"draws": {name: fake_entry(name) for name in probe_site.OPENS}, "heaviest": probe_site.SWITCH_DRAW,
            "rgb": {}, "folder": str(folder), "live_look": live_look}
    image = {"sem": np.zeros((2, 2), np.uint8), "inst": np.array([[1, 9], [1, 1]], np.uint16),
             "depth": np.ones((2, 2), np.float32)}

    def opened(app, usd, scene_id, first, record, previous, rgb, products):
        calls.append(("open", usd))
        record.update(opened=True, open_done=True)
        return {"camera": None, "stage": None}

    def shot(opened_, rgb, key, state, name, what):
        state["shots"].append({"name": name, "key": key, "what": what, "repeat": None, "settle_s": [0.0],
                               "capture_s": [0.5, 0.5]})
        return {"cap": {"inst": (None, {})}, "repeat": None, "settle_s": [0.0], "capture_s": [0.5, 0.5]}

    def materials(app, plan_, state, previous):
        calls.append(("materials",))
        state["reached"].add(probe_site.PROBE)
        return previous
    monkeypatch.setattr(probe_site, "open_hashes", lambda entry: {})
    monkeypatch.setattr(probe_site, "open_and_attach", opened)
    monkeypatch.setattr(RF, "pose_camera", lambda cam, record: None)
    monkeypatch.setattr(probe_site, "shot", shot)
    monkeypatch.setattr(probe_site, "encoded", lambda cap, path_value: {k: v.copy() for k, v in image.items()})
    monkeypatch.setattr(probe_site, "instance_findings", lambda cap, enc, entry: {"paths": 0})
    for name in ("carry_frame", "look_switch", "dirt_switch", "kind_switches"):     # the frame: 2nd or 3rd argument
        where = 1 if name == "carry_frame" else 2
        monkeypatch.setattr(probe_site, name, lambda *args, name=name, where=where: calls.append(
            (name, args[where]["key"])))
    monkeypatch.setattr(probe_site, "gpu_memory", lambda: {"used_mib": 1})
    monkeypatch.setattr(probe_site, "settle", lambda opened_, rgb: None)
    monkeypatch.setattr(probe_site, "materials", materials)
    state = probe_site.new_state()
    probe_site.session(None, plan, state)
    return plan, state, calls, folder


def test_session_order_and_progress(tmp_path, monkeypatch):
    # the carryover stages first, then the plates, then the full stage of the switches and the cost, and the full
    # stage of the floor dirt last; a progress file after each frame and after the plates; the look-by-open record
    # compares the full and the carryover base shots of the same frames, leaving out the added kinds' pixels
    import probe_site
    plan, state, calls, folder = stand_in_session(monkeypatch, tmp_path, live_look=True)
    opens = ["/".join(call[1].split("/")[2:4]) if call[0] == "open" else call[0] for call in calls
             if call[0] in ("open", "materials")]
    assert opens == ["carryover/c052_d09", "carryover/c000_d06", "materials", "full/c040_d02", "full/c000_d06"]
    assert [c[0] for c in calls].count("look_switch") == 2 and [c[0] for c in calls].count("dirt_switch") == 2
    assert state["reached"] == set(probe_site.OPENS) | {probe_site.PROBE}
    files = sorted(os.listdir(folder))
    assert len(files) == 11 and all(f.startswith("progress_") for f in files)     # 4 x 2 frames, plates, 2 dirt
    assert sorted(int(f.split("_")[1]) for f in files) == list(range(1, 12))          # numbered in their order
    dirt_stage = [c[0] for c in calls[[c[1] if c[0] == "open" else "" for c in calls].index(
        "D:/x/full/c000_d06/stage.usdc"):]]
    assert dirt_stage == ["open", "dirt_switch", "dirt_switch"]       # the base shots of every frame came first
    assert [row["key"] for row in state["look_by_open"]] == ["c000_d06_f0", "c000_d06_f1"]
    assert all(row["pass"] and row["site_pixels"] == 1 for row in state["look_by_open"])


def test_session_without_live_look(tmp_path, monkeypatch):
    # --without-live-look leaves check 4's live switch out and says why; check 4 then fails with that reason and
    # keeps the look-by-open record
    import probe_site
    plan, state, calls, folder = stand_in_session(monkeypatch, tmp_path, live_look=False)
    assert "look_switch" not in [c[0] for c in calls] and "GPU" in state["look_skipped"]
    passed, detail = probe_site.check_look(plan, state)
    assert not passed and detail["live_switch"] == "not run" and detail["reason"] == state["look_skipped"]
    assert len(detail["look_by_open"]) == 2


def test_report_from_progress(tmp_path, monkeypatch):
    # after a session that died, report.json is written from the last progress file: its rows, its reached stages,
    # the stop named, never over an existing report
    import probe_site
    monkeypatch.setattr(RF, "versions", lambda isaac: (_ for _ in ()).throw(AssertionError("no pxr here")))
    folder = tmp_path / "site_run_2"
    probe_site.make_run_folder(str(folder))
    plan = stand_in_plan(str(folder))
    state = probe_site.new_state()
    state["opens"].extend(good_open(name) for name in probe_site.OPENS)
    state["reached"].update(probe_site.OPENS[:2])
    probe_site.save_progress(plan, state, 1, "first")
    state["reached"].update(probe_site.OPENS[2:])
    probe_site.save_progress(plan, state, 2, "second")
    path = probe_site.report_from_progress(plan, str(folder))
    with open(path, encoding="utf-8") as f:
        report = json.load(f)
    assert report["from_progress"].endswith("progress_2_second.json") and report["checks"]["1"]["pass"] is True
    assert report["checks"]["2"]["pass"] is True              # every stage reached, as the last progress file says
    assert "without a report" in report["stopped"]["reason"] and report["pass"] is False
    with pytest.raises(FileExistsError):
        probe_site.report_from_progress(plan, str(folder))


def test_main_options():
    import probe_site
    assert probe_site.parse_args([]).without_live_look is False
    assert probe_site.parse_args(["--without-live-look"]).without_live_look is True
    assert probe_site.parse_args(["--report-from", "D:/isaac/out/m3/probe/site_run_2"]).report_from.endswith("run_2")


def switch_stand_ins(monkeypatch, calls):
    """Stand-ins for the shots, the settle captures and the session-layer edits of kind_switches and dirt_switch."""
    import probe_site
    image = {"sem": np.zeros((2, 2), np.uint8), "inst": np.ones((2, 2), np.uint16),
             "depth": np.ones((2, 2), np.float32)}
    monkeypatch.setattr(probe_site, "set_visibility", lambda stage, path, visible: calls.append(
        ("visible" if visible else "invisible", path)) or ("inherited" if visible else "invisible"))
    monkeypatch.setattr(probe_site, "set_dirt", lambda stage, subsets, on: calls.append(("dirt", on)) or True)
    monkeypatch.setattr(probe_site, "shot", lambda opened, rgb, key, state, name, what: calls.append(("shot", what))
                        or {"cap": {"hdr": np.zeros((2, 2, 4), np.float16), "inst": (None, {})}, "repeat": None,
                            "settle_s": [0.0], "capture_s": [0.1, 0.1]})
    monkeypatch.setattr(probe_site, "late_reading", lambda *args: calls.append(("late",)) or {"captures": 6})
    monkeypatch.setattr(RF, "capture_both", lambda opened, rgb: calls.append(("settle",)))
    monkeypatch.setattr(probe_site, "encoded", lambda cap, path_value: {k: v.copy() for k, v in image.items()})
    return image


def test_switches_settle_after_each_restore(monkeypatch):
    # the brief's capture rule: SETTLE_CAPTURES settle captures after every session-layer switch, the restores
    # included, so that the next switch never follows a restore with no capture between them
    import probe_site
    calls = []
    image = switch_stand_ins(monkeypatch, calls)
    state = probe_site.new_state()
    base = {"cap": {"hdr": np.zeros((2, 2, 4), np.float16), "inst": (None, {})}, "repeat": None}
    entry = {"name": "full/c040_d02", "kinds": {"ladder": [5], "cone": [6]}, "path_value": {},
             "kind_paths": {"ladder": "/L", "cone": "/C"}}
    probe_site.kind_switches({"stage": None}, {}, {"key": "k"}, base, dict(image), entry, state)
    settle = [("settle",)] * probe_site.render_frames.SETTLE_CAPTURES
    assert calls == ([("invisible", "/L"), ("shot", "off:ladder"), ("visible", "/L")] + settle
                     + [("invisible", "/C"), ("shot", "off:cone"), ("visible", "/C")] + settle)
    calls.clear()
    entry = {"name": "full/c000_d06", "path_value": {}, "dirt": {"meshes": {}}}
    probe_site.dirt_switch({"stage": None}, {}, {"key": "k", "pose": {"x": 0.0, "y": 0.0, "z": 1.0, "yaw_deg": 0.0,
                                                                       "pitch_deg": 0.0, "roll_deg": 0.0}},
                           base, dict(image), entry, state)
    assert calls == [("dirt", False), ("shot", "dirt:off"), ("late",), ("dirt", True)] + settle
    assert "floor_top_named" not in state["dirt"][-1]               # late round 2: no floor_top subset to name


def test_set_visibility_restores_by_an_explicit_value():
    # a kind is shown again by an explicit "inherited" in the session layer, never by clearing the opinion: a cleared
    # opinion left the restored kind out of Isaac's label annotators (task-13-check/restore_probe.py), an explicit
    # value did not; the root layer stays as it was
    from pxr import Sdf, UsdGeom
    import probe_site
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/Site/Added/ladder")
    root_text = stage.GetRootLayer().ExportToString()
    path = "/World/Site/Added/ladder"
    assert probe_site.set_visibility(stage, path, visible=False) == "invisible"
    assert probe_site.set_visibility(stage, path, visible=True) == "inherited"
    spec = stage.GetSessionLayer().GetAttributeAtPath(Sdf.Path(path).AppendProperty("visibility"))
    assert spec is not None and spec.default == UsdGeom.Tokens.inherited
    assert stage.GetRootLayer().ExportToString() == root_text


def test_set_dirt_rebinds_whole_meshes_explicitly():
    # late round 2: the floor dirt switch binds each slab mesh (dirt_slabs' "meshes") to its "off" material in the
    # session layer and back to its "on" one by an explicit target, never by removing the opinion; the root layer
    # stays as it was
    from pxr import Sdf, UsdShade
    import probe_site
    stage = Usd.Stage.CreateInMemory()
    mesh = stage.DefinePrim("/World/Building/Storey_0/E0127", "Mesh")
    looks = {name: UsdShade.Material.Define(stage, f"/World/Looks/{name}") for name in ("slab", "slab_dirt_1")}
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(looks["slab_dirt_1"])
    root_text = stage.GetRootLayer().ExportToString()
    meshes = {"/World/Building/Storey_0/E0127": {"off": "/World/Looks/slab", "on": "/World/Looks/slab_dirt_1"}}
    for on, want in ((False, "/World/Looks/slab"), (True, "/World/Looks/slab_dirt_1")):
        assert probe_site.set_dirt(stage, meshes, on=on)
        bound = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        assert str(bound.GetPath()) == want
        spec = stage.GetSessionLayer().GetRelationshipAtPath(
            Sdf.Path("/World/Building/Storey_0/E0127").AppendProperty("material:binding"))
        assert spec is not None and list(spec.targetPathList.explicitItems) == [Sdf.Path(want)]
    assert stage.GetRootLayer().ExportToString() == root_text
    entry = {"dirt": {"meshes": meshes}, "path_value": {"/World/Building/Storey_0/E0127": 128}}
    assert probe_site.dirt_slabs(entry) == {128}
