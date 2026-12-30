"""M5 Task 14: the Isaac probes of M5 (probe_m5.py), without Isaac Sim.

The pass rules were fixed in the ledger before any probe run ("Task 14 Step 1, pass rules fixed before any probe run"):
(1) sky orientation: a white plate under a rolled sky reads look_probe_stage.predict's value within 3 %; (2) even
light: unblocked plates facing up, down and sideways read 1.0 within 3 %; (3) people: every posed character of one
draw gives class 12 and its id + 1 in the label product, and its pixels' points lie within 1 mm of its box, edge
pixels apart; (4) materials: labels equal with and without the material layer on one frame (sem and inst equal), the
stage's draw_usd.digest equal. Rule 3's tolerance follows people_var.BOX_TOL_M since the user's 5 cm of 13 Dec 2026
(M5 Task 21): the tests that took a pixel 2 mm out as failing take one 60 mm out, and the edge pixel
that is counted apart lies 100 mm out (50 mm before, the new tolerance itself).

The check functions take captured arrays and are tested here on synthetic ones (a reading 2.9 % off passes and 3.1 %
off fails, a posed character's pixel with the wrong id fails, and so on). The plan's loading before start() and the
session run with stand-ins for Kit over synthetic layers, stages and records in pytest's temp folder and the real plan
proto1213 (read only); the draw's built stage is a stand-in too, so nothing under D:/isaac/out/m5 is read or written.

--light single (M5 Task 25, design 5.12 (1)) runs rule 1 on the draw's single layer in place of its sky layer: the
single set's one fixed sky, rolled a quarter turn (3072 of the real sky's 4096 columns), a roll that rule 1 accepts;
--light varied, the default, keeps the sky layer, and rules 2 to 4 stay as they are.
"""
import json
import math
import os
import sys
import types

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdLux

import camera as C
import clutter
import compare
import encode as E
import even_light
import isaac_app as A
import jsnum
import labels
import look
import look_probe_stage as LPS
import m5_paths as M5P
import m5_stages as M5S
import paths as P
import people_var
import probe_look
import probe_m5 as PM
import render_frames as RF
import render_list as RL
import site_models
from conftest import import_closure, loaded_on_import

SAMEDATA = os.path.join(P.PROJECT, "scripts", "samedata")
if SAMEDATA not in sys.path:
    sys.path.append(SAMEDATA)
import plan as PL  # noqa: E402  (scripts/samedata/plan.py, the one reader of plans)

PLAN = "proto1213"
PLAN_FILE = os.path.join(P.PROJECT, "work", "out", "samedata", "plans", PLAN + ".json")
needs_plan = pytest.mark.skipif(not os.path.isfile(PLAN_FILE), reason=f"plan {PLAN} missing")
NORMALS = {"up": (0.0, 0.0, 1.0), "down": (0.0, 0.0, -1.0), "plus_x": (1.0, 0.0, 0.0), "minus_x": (-1.0, 0.0, 0.0),
           "plus_y": (0.0, 1.0, 0.0), "minus_y": (0.0, -1.0, 0.0)}


@pytest.fixture(autouse=True)
def keep_argv(monkeypatch):
    """main cuts sys.argv to the script name; the teardown puts pytest's sys.argv back."""
    monkeypatch.setattr(sys, "argv", list(sys.argv))


# ------------------------------------------------------------------------------------------------ the rules

def test_the_ledger_rules():
    assert PM.SKY_TOL == PM.EVEN_TOL == 0.03
    assert PM.EVEN_READING == 1.0 == even_light.EVEN_SKY
    assert PM.WORKER_CODE == 12 == labels.CODE["worker"]
    # rule 3's tolerance follows the people fit's, the user's 5 cm of 13 Dec 2026 (its 1 mm was that
    # constant's old value); M3's box check keeps its 1 mm
    assert PM.box_tol_m() == people_var.BOX_TOL_M == 0.05 and compare.BOX_TOL_M == 0.001
    assert PM.PLATES == tuple(NORMALS)
    assert PM.TITLES == {1: "sky orientation", 2: "even light", 3: "people", 4: "materials"}
    assert set(PM.RULES) == {"1", "2", "3", "4"}
    assert "within 3 %" in PM.RULES["1"] and "1.0 within 3 %" in PM.RULES["2"]
    assert "class 12" in PM.RULES["3"] and "edge pixels apart" in PM.RULES["3"]
    assert "within people_var.BOX_TOL_M (the user's 5 cm) of its box" in PM.RULES["3"]
    assert "draw_usd.digest" in PM.RULES["4"]


# ------------------------------------------------------------------------------------------------ sky and even light

EXPECTED = {plate: [0.4 + 0.1 * k, 0.5, 0.6 - 0.05 * k] for k, plate in enumerate(NORMALS)}


def reading(rgb):
    """A plate's reading in probe_look.plate_reading's form."""
    rgb = [float(v) for v in rgb]
    return {"rgb": rgb, "mean": float(np.mean(rgb)), "pixels": 100}


@pytest.mark.parametrize("factor,passed", [(1.029, True), (0.971, True), (1.0, True), (1.031, False),
                                           (0.969, False)])
def test_sky_plates_read_predict_within_three_percent(factor, passed):
    # one channel of one plate off by the factor; then every channel of every plate
    readings = {plate: reading(rgb) for plate, rgb in EXPECTED.items()}
    red, green, blue = EXPECTED["plus_x"]
    readings["plus_x"] = reading([red, green * factor, blue])
    ok, detail = PM.check_sky(readings, EXPECTED)
    assert ok is passed and detail["plates"]["plus_x"]["pass"] is passed
    assert detail["plates"]["plus_x"]["shares"][1] == pytest.approx(factor)
    assert detail["plates"]["plus_x"]["worst"] == pytest.approx(abs(factor - 1.0))
    assert all(detail["plates"][plate]["pass"] for plate in NORMALS if plate != "plus_x")
    assert detail["tolerance"] == 0.03 and detail["plates"]["up"]["expected"] == EXPECTED["up"]
    whole = {plate: reading(np.array(rgb) * factor) for plate, rgb in EXPECTED.items()}
    assert PM.check_sky(whole, EXPECTED)[0] is passed


def test_sky_needs_every_plate():
    readings = {plate: reading(rgb) for plate, rgb in EXPECTED.items()}
    assert PM.check_sky(readings, EXPECTED)[0] is True
    for plate in ("down", "minus_y"):
        missing = dict(readings, **{plate: None})                   # no pixel of the plate was seen
        ok, detail = PM.check_sky(missing, EXPECTED)
        assert ok is False and detail["plates"][plate]["reading"] is None and not detail["plates"][plate]["pass"]
        gone = {name: value for name, value in readings.items() if name != plate}
        assert PM.check_sky(gone, EXPECTED)[0] is False


@pytest.mark.parametrize("factor,passed", [(1.029, True), (0.971, True), (1.031, False), (0.969, False)])
def test_even_plates_read_one_within_three_percent(factor, passed):
    readings = {plate: reading([1.0, 1.0, 1.0]) for plate in NORMALS}
    for plate in ("up", "down", "plus_y"):                           # up, down and a side, each alone
        off = dict(readings, **{plate: reading([1.0, 1.0, factor])})
        ok, detail = PM.check_even(off)
        assert ok is passed and detail["plates"][plate]["expected"] == [1.0, 1.0, 1.0]
        assert detail["plates"][plate]["shares"][2] == pytest.approx(factor)
    assert PM.check_even(readings)[0] is True
    assert PM.check_even(dict(readings, minus_x=None))[0] is False


def test_sky_expectation_is_predict_of_the_rolled_texture():
    # the expectation is look_probe_stage.predict of the rolled texture times the radiance per texel that the dome
    # shows; a sky turned by half a turn swaps what the plates facing +x and -x read
    h, w = 16, 32
    texture = np.full((h, w, 3), 1.0, np.float32)
    azimuth = LPS.column_azimuths(w)
    texture[:, np.abs((azimuth - 90.0 + 180.0) % 360.0 - 180.0) < 45.0] = (3.0, 2.0, 1.0)   # bright around +x
    found = PM.sky_expected(texture, NORMALS, 2.0)
    assert list(found) == list(NORMALS)
    for plate, normal in NORMALS.items():
        assert found[plate] == pytest.approx(list(LPS.predict(texture, normal) * 2.0), rel=1e-12)
        assert all(isinstance(v, float) for v in found[plate])
    assert found["plus_x"][0] > 1.2 * found["minus_x"][0]
    turned = PM.sky_expected(np.roll(texture, w // 2, axis=1), NORMALS, 2.0)
    assert turned["minus_x"] == pytest.approx(found["plus_x"]) and turned["plus_x"] == pytest.approx(found["minus_x"])
    assert turned["up"] == pytest.approx(found["up"])
    record = {"authored": {look.SKY_PATH: {"inputs:intensity": 3.0, "inputs:texture:file": "x.hdr"}}}
    assert PM.sky_scale(record) == 3.0 / look.CALIBRATION["dome"]


# ------------------------------------------------------------------------------------------------ people

H, W = 12, 16
BLOCK = (slice(2, 10), slice(3, 13))           # the character's pixels in a capture from above
DOWN = {"x": 10.0, "y": 20.0, "z": 3.0, "yaw_deg": 0.0, "pitch_deg": 90.0, "roll_deg": 0.0}
MESH = "/World/Site/Browser/worker/Person_00901/Character/Body"
OTHER = "/World/Site/Browser/worker/Person_00905/Character/Body"
DEBRIS = "/World/Site/Browser/debris/Item_00300/rubble_v1"
RAW = {"1": "/World/Ground", "5": MESH, "6": OTHER, "7": DEBRIS}
WORKERS = [902, 906, 951]                      # the draw's browser workers: 901 and 905 posed, 950 kept


def block_points(pose, depths):
    """The points of BLOCK's pixels at each depth of depths (m along the optical axis) seen from pose."""
    rows, cols = np.mgrid[BLOCK]
    dirs = E.pixel_directions(pose, rows.ravel(), cols.ravel())
    origin = C.usd_camera_matrix(pose)[3, :3]
    return np.concatenate([origin + d * dirs for d in depths])


def box_around(points, margin=0.3, z0=0.0, z1=1.8, shift=(0.0, 0.0)):
    """A site item's box (obb, z0, z1) over the points' plan extent with margin, moved by shift."""
    lo, hi = points.min(axis=0) - margin, points.max(axis=0) + margin
    return {"obb": {"cx": (lo[0] + hi[0]) / 2 + shift[0], "cy": (lo[1] + hi[1]) / 2 + shift[1], "ux": 1.0,
                    "uy": 0.0, "a": (hi[0] - lo[0]) / 2, "b": (hi[1] - lo[1]) / 2}, "z0": z0, "z1": z1,
            "side": {"x": 0.0, "y": 0.0, "yaw": 0.0}}


def person(item=901, mesh=MESH, shift=(0.0, 0.0)):
    return {"item": item, "value": item + 1, "person": mesh.rsplit("/", 2)[0], "meshes": [mesh],
            "box": box_around(block_points(DOWN, (1.1, 1.6)), shift=shift)}


def people_capture(pose=DOWN, height=1.5):
    """(the encoded arrays, the raw instance product) of a capture from above: the character's mesh over BLOCK at
    height above the floor (z 0), the ground elsewhere."""
    sem = np.zeros((H, W), np.uint8)
    inst = np.zeros((H, W), np.uint16)
    ids = np.ones((H, W), np.uint32)
    depth = np.full((H, W), pose["z"], np.float32)
    sem[BLOCK], inst[BLOCK], ids[BLOCK], depth[BLOCK] = 12, 902, 5, pose["z"] - height
    return {"sem": sem, "inst": inst, "depth": depth}, (ids, dict(RAW))


def above(mm):
    """The depth of a pixel of BLOCK whose point lies mm above the box top (z 1.8) when seen from DOWN."""
    return DOWN["z"] - (1.8 + mm / 1000.0)


def edit(case, enc, raw):
    """Break the capture as case says; interior pixel (5, 7), edge pixel (2, 7) (BLOCK's top row)."""
    ids = raw[0]
    if case == "inside_0.9mm":
        enc["depth"][5, 7] = above(0.9)
    elif case == "outside_2mm":
        enc["depth"][5, 7] = above(2.0)
    elif case == "outside_60mm":
        enc["depth"][5, 7] = above(60.0)
    elif case == "edge_100mm":
        enc["depth"][2, 7] = above(100.0)
    elif case == "no_depth":
        enc["depth"][5, 7] = np.inf
    elif case == "class_11":
        enc["sem"][5, 7] = 11
    elif case == "wrong_id":
        enc["inst"][5, 7] = 903                 # the character's mesh, another value
    elif case == "unknown":                     # a worker's class on a debris item's value
        ids[5, 7], enc["inst"][5, 7] = 7, 301
    elif case == "other_inside":                # the other posed character's mesh inside this one, 3 x 3 pixels
        ids[4:7, 6:9], enc["inst"][4:7, 6:9] = 6, 906


@pytest.mark.parametrize("case,passed,field,count", [
    ("clean", True, "outside", 0), ("inside_0.9mm", True, "outside", 0), ("outside_2mm", True, "outside", 0),
    ("outside_60mm", False, "outside", 1), ("edge_100mm", True, "outside_edge", 1), ("no_depth", False, "outside", 1),
    ("class_11", False, "class_wrong", 1), ("wrong_id", False, "wrong_id", 1), ("unknown", False, "unknown", 1),
    ("other_inside", False, "outside", 1)])
def test_people_check_on_a_synthetic_capture(case, passed, field, count):
    # the user's 5 cm of 13 Dec 2026: a pixel 2 mm out, which failed under the rule's 1 mm, passes, and
    # one 60 mm out fails; the edge pixel that is counted apart lies 100 mm out (50 mm before, now the tolerance)
    posed = [person(), person(905, OTHER, shift=(50.0, 0.0))]
    enc, raw = people_capture()
    edit(case, enc, raw)
    row = PM.people_row(enc, raw, DOWN, posed, WORKERS)
    other = {"key": "people:905:0", **PM.people_row(*people_capture_of_other(), OTHER_POSE, posed, WORKERS)}
    ok, detail = PM.check_people([{"key": "people:901:0", **row}, other], posed)
    assert ok is passed, detail
    if field == "unknown":
        assert detail["unknown"] == count
    elif case == "other_inside":
        assert detail["characters"]["906"][field] == count == row["findings"]["906"]["outside"]
    else:
        assert detail["characters"]["902"][field] == count == row["findings"]["902"][field]
    found = row["findings"]["902"]
    assert found["pixels"] == 80 - {"unknown": 1, "other_inside": 9}.get(case, 0)
    excess = {"inside_0.9mm": 0.9, "outside_2mm": 2.0, "outside_60mm": 60.0}
    if case in excess:
        assert found["excess_max_mm"] == pytest.approx(excess[case], abs=1e-3)
    if case in ("clean", "edge_100mm"):
        assert found["excess_max_mm"] == 0.0 and found["off_edge"] == 48      # 8 x 10 less its 32 edge pixels
    json.dumps(detail)                          # the detail goes into the record as it is


OTHER_POSE = dict(DOWN, x=DOWN["x"] + 50.0)     # above the other posed character, 50 m along x


def people_capture_of_other():
    """(the encoded arrays, the raw instance product) of a view of the other posed character (905) from OTHER_POSE:
    its mesh over BLOCK, its points inside its box (person(905, OTHER, shift=(50.0, 0.0)))."""
    enc, (ids, raw) = people_capture(OTHER_POSE)
    enc["inst"][BLOCK], ids[BLOCK] = 906, 6
    return enc, (ids, raw)


def test_people_check_needs_every_posed_character_seen():
    posed = [person(), person(905, OTHER, shift=(50.0, 0.0))]
    enc, raw = people_capture()
    row = {"key": "people:901:0", **PM.people_row(enc, raw, DOWN, posed, WORKERS)}
    ok, detail = PM.check_people([row], posed)             # 905 has no pixel in any view
    assert ok is False and detail["characters"]["906"]["pixels"] == 0 and detail["characters"]["902"]["pass"]
    assert PM.check_people([row], posed[:1])[0] is True
    assert PM.check_people([row], [])[0] is False            # no posed character: nothing was tested
    thin = people_capture()                                  # two pixels wide: every pixel lies on an edge
    thin[0]["sem"][:], thin[0]["inst"][:], thin[1][0][:] = 0, 0, 1
    thin[0]["sem"][3:9, 5:7], thin[0]["inst"][3:9, 5:7], thin[1][0][3:9, 5:7] = 12, 902, 5
    row = {"key": "people:901:0", **PM.people_row(*thin, DOWN, posed[:1], WORKERS)}
    ok, detail = PM.check_people([row], posed[:1])
    assert ok is False and detail["characters"]["902"]["pixels"] == 12 and detail["characters"]["902"]["off_edge"] == 0
    refused = {"key": "people:901:1", **PM.people_row({"refusal": "instance id 5: 'x' is not ..."}, None, DOWN,
                                                       posed[:1], WORKERS)}
    ok, detail = PM.check_people([dict(row, **PM.people_row(*people_capture(), DOWN, posed[:1], WORKERS)), refused],
                                 posed[:1])
    assert ok is False and detail["refused"] == ["people:901:1"]


def test_people_views_add_up():
    # two views of one character: its pixels and counts add up over the views, and one broken view fails it (a pixel
    # 60 mm out, past the user's 5 cm of 13 Dec 2026; 2 mm out under the rule's 1 mm)
    posed = [person()]
    first = {"key": "people:901:0", **PM.people_row(*people_capture(), DOWN, posed, WORKERS)}
    second = {"key": "people:901:1", **PM.people_row(*people_capture(height=1.4), DOWN, posed, WORKERS)}
    ok, detail = PM.check_people([first, second], posed)
    assert ok and detail["characters"]["902"]["pixels"] == 160 and detail["characters"]["902"]["views"] == 2
    enc, raw = people_capture(height=1.4)
    edit("outside_60mm", enc, raw)
    broken = {"key": "people:901:1", **PM.people_row(enc, raw, DOWN, posed, WORKERS)}
    ok, detail = PM.check_people([first, broken], posed)
    assert not ok and detail["characters"]["902"]["outside"] == 1
    assert detail["characters"]["902"]["excess_max_mm"] == pytest.approx(60.0, abs=1e-3)


@pytest.mark.parametrize("mm,passed", [(30.0, True), (60.0, False)])
def test_people_check_takes_the_users_5_cm(monkeypatch, mm, passed):
    # the user's decision of 13 Dec 2026: rule 3's tolerance is the people fit's, people_var.BOX_TOL_M,
    # 0.05 m. A posed character seen from above with every pixel 3 cm over its box top passes, one 6 cm over fails, and
    # its excess is recorded; the check reads people_var's constant when it runs, so 2 cm there fails both
    posed = [person()]
    enc, raw = people_capture(height=1.8 + mm / 1000.0)              # the box top at z 1.8
    ok, detail = PM.check_people([{"key": "people:901:0", **PM.people_row(enc, raw, DOWN, posed, WORKERS)}], posed)
    found = detail["characters"]["902"]
    assert ok is passed and found["pass"] is passed and detail["box_tol_m"] == people_var.BOX_TOL_M == 0.05
    assert (found["pixels"], found["off_edge"], found["outside"]) == (80, 48, 0 if passed else 48)
    assert found["excess_max_mm"] == pytest.approx(mm, abs=1e-3)
    monkeypatch.setattr(people_var, "BOX_TOL_M", 0.02)
    ok, detail = PM.check_people([{"key": "people:901:0", **PM.people_row(enc, raw, DOWN, posed, WORKERS)}], posed)
    assert ok is False and detail["characters"]["902"]["outside"] == 48 and detail["box_tol_m"] == 0.02


def test_box_distance_is_the_fit_rule():
    # the distance of world points from a site item's box (site.json's obb, z0 and z1, clutter.frame_parts) is the
    # distance that people_var's fit takes in the item frame (site_models.box_excess of item_bounds), also for a box
    # turned by 90 degrees (wider than long)
    for sx, sy in ((0.5, 0.3), (0.3, 0.7)):
        local = [{"shape": "box", "lu": 0.05, "lv": -0.02, "lz": 0.9, "sx": sx, "sy": sy, "sz": 1.8, "dyaw": 0.3,
                  "mat": "x", "axis": "z"},
                 {"shape": "cyl", "lu": -0.1, "lv": 0.1, "lz": 0.2, "sx": 0.2, "sy": 0.2, "sz": 0.4, "dyaw": 0.0,
                  "mat": "x", "axis": "z"}]
        side = clutter.Side(x=12.0, y=-4.0, yaw=0.7, spec={}, sizes={}, local=local)
        framed = clutter.frame_parts(local, side.x, side.y, side.yaw, 3.6)
        item = {"obb": framed["obb"], "z0": framed["z0"], "z1": framed["z1"]}
        rng = np.random.default_rng(5)
        uvz = rng.uniform(-1.2, 1.2, (400, 3)) + (0.0, 0.0, 0.9)
        c, s = jsnum.js_cos(side.yaw), jsnum.js_sin(side.yaw)
        world = np.column_stack([side.x + uvz[:, 0] * c - uvz[:, 1] * s, side.y + uvz[:, 0] * s + uvz[:, 1] * c,
                                 3.6 + uvz[:, 2]])
        expected = [site_models.box_excess(point[None], side) for point in uvz]
        assert PM.box_distance(world, item) == pytest.approx(expected, abs=1e-9)
        assert any(value == 0.0 for value in expected) and any(value > 0.1 for value in expected)


def test_person_views_look_at_the_box():
    item = {"obb": {"cx": 5.0, "cy": 7.0, "ux": 0.6, "uy": 0.8, "a": 0.3, "b": 0.2}, "z0": 3.6, "z1": 5.4,
            "side": {"x": 5.1, "y": 6.9, "yaw": 0.4}}
    views = PM.person_views(item)
    assert len(views) == len(PM.VIEW_TURNS_DEG) == 8 and PM.VIEW_TURNS_DEG[0] == 0.0
    centre = np.array([5.0, 7.0, 4.5])
    for turn, pose in zip(PM.VIEW_TURNS_DEG, views):
        assert set(pose) == {"x", "y", "z", "yaw_deg", "pitch_deg", "roll_deg"}
        position = np.array([pose["x"], pose["y"], pose["z"]])
        assert position[2] == pytest.approx(centre[2] + PM.VIEW_RISE_M)
        flat = position[:2] - centre[:2]
        assert math.hypot(*flat) == pytest.approx(PM.VIEW_DISTANCE_M)
        heading = math.degrees(math.atan2(flat[1], flat[0]))
        assert (heading - math.degrees(0.4) - turn + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=1e-9)
        image = C.project_usd(C.usd_camera_matrix(pose), C.usd_lens(), centre[None])[0]
        assert image == pytest.approx([960.0, 540.0], abs=1e-6)       # the box's centre at the image's centre


def test_posed_people_from_the_record():
    items = [{"id": 901, "group": "browser", "kind": "worker", **box_around(block_points(DOWN, (1.5,)))},
             {"id": 950, "group": "browser", "kind": "worker", **box_around(block_points(DOWN, (1.5,)))},
             {"id": 300, "group": "browser", "kind": "debris", **box_around(block_points(DOWN, (1.5,)))},
             {"id": 990, "group": "added", "kind": "worker_low", **box_around(block_points(DOWN, (1.5,)))}]
    record = {"people": [{"item": 901, "person": "/World/Site/Browser/worker/Person_00901", "meshes": [MESH]}],
              "path_value": {MESH: 902}}
    posed, workers = PM.posed_people(items, record)
    assert workers == [902, 951]
    assert posed == [{"item": 901, "value": 902, "person": "/World/Site/Browser/worker/Person_00901",
                      "meshes": [MESH], "box": {key: items[0][key] for key in ("obb", "z0", "z1", "side")}}]
    for bad in (300, 990, 777):
        with pytest.raises(ValueError, match=str(bad)):
            PM.posed_people(items, {"people": [{"item": bad, "person": "/x", "meshes": [MESH]}]})
    assert PM.posed_people(items, {"people": []}) == ([], [902, 951])


# ------------------------------------------------------------------------------------------------ materials

def labels_of(sem=1, inst=2, depth=4.0):
    return {"sem": np.full((4, 6), sem, np.uint8), "inst": np.full((4, 6), inst, np.uint16),
            "depth": np.full((4, 6), depth, np.float32)}


def test_materials_labels_equal():
    same = {"with": "a" * 64, "without": "a" * 64, "build": "a" * 64}
    ok, detail = PM.check_materials(labels_of(), labels_of(), same)
    assert ok and (detail["sem_differ"], detail["inst_differ"], detail["depth_differ"]) == (0, 0, 0)
    assert detail["digest_equal"] is True and detail["digest_is_the_build"] is True
    ok, detail = PM.check_materials(labels_of(depth=4.5), labels_of(), same)    # depth decides nothing
    assert ok and detail["depth_differ"] == 24
    one = labels_of()
    one["sem"][1, 2] = 3
    ok, detail = PM.check_materials(one, labels_of(), same)
    assert not ok and detail["sem_differ"] == 1 and detail["inst_differ"] == 0
    one = labels_of()
    one["inst"][0, 0] = 9
    ok, detail = PM.check_materials(labels_of(), one, same)
    assert not ok and detail["inst_differ"] == 1
    ok, detail = PM.check_materials(labels_of(), labels_of(), dict(same, without="b" * 64))
    assert not ok and detail["digest_equal"] is False
    ok, detail = PM.check_materials(labels_of(), labels_of(), dict(same, build="c" * 64))   # recorded only
    assert ok and detail["digest_is_the_build"] is False
    ok, detail = PM.check_materials({"refusal": "instance id 3: '/x' is not ..."}, labels_of(), same)
    assert not ok and detail["refusal"]["with"].startswith("instance id 3")
    small = {name: array[:2] for name, array in labels_of().items()}
    ok, detail = PM.check_materials(small, labels_of(), same)
    assert not ok and detail["sem_differ"] == -1


def test_encoded_names_a_refusal():
    cap = {"sem": (np.array([[1, 2]], np.uint32), {"1": {"class": "slab"}, "2": {"class": "worker"}}),
           "inst": (np.array([[3, 4]], np.uint32), {"3": "/World/Building/E0001", "4": MESH}),
           "depth": np.array([[1.0, 2.0]], np.float32)}
    found = PM.encoded(cap, {"/World/Building/E0001": 2, MESH: 902})
    assert found["sem"].tolist() == [[1, 12]] and found["inst"].tolist() == [[2, 902]]
    assert found["depth"].tolist() == [[1.0, 2.0]]
    refused = PM.encoded(cap, {"/World/Building/E0001": 2})
    assert set(refused) == {"refusal"} and MESH in refused["refusal"]


# ------------------------------------------------------------------------------------------------ places

def test_run_folder(tmp_path):
    root = tmp_path / "probe"
    assert PM.run_folder(str(root)) == P.posix(str(root / "run_1"))
    for name in ("run_1", "run_3.20261213-0400", "run_x", "other_7", "run_02a"):
        (root / name).mkdir(parents=True)
    assert PM.run_folder(str(root)) == P.posix(str(root / "run_4"))


def test_parse_args():
    args = PM.parse_args([])
    assert (args.plan, args.draw, args.frame, args.light) == (PLAN, None, None, "varied")
    args = PM.parse_args(["--plan", "aksam1212", "--draw", "c040_d02", "--frame", "robot_browser-0010"])
    assert (args.plan, args.draw, args.frame) == ("aksam1212", "c040_d02", "robot_browser-0010")
    assert PM.parse_args(["--light", "single"]).light == "single" and PM.parse_args(["--light", "varied"]).light
    assert PM.LIGHTS == {"varied": "sky", "single": "single"} and PM.DEFAULT_LIGHT == "varied"
    for argv in (["--plan", "../x"], ["--draw", "a b"], ["--frame", "real_f0001"], ["--sets", "even"],
                 ["--light", "even"], ["--light", "sky"], ["--light"]):
        with pytest.raises(SystemExit):
            PM.parse_args(argv)


def test_single_roll_is_a_roll_rule_1_accepts():
    # the single layer's record (single_light.write_layer's form) names the single set's fixed clear sky, rolled a
    # quarter turn, 3072 of its 4096 columns (design 5.12 (1)): a clear and rolled sky, as rule 1 needs; a roll of 0
    # or of the whole width would not be one
    record = {"format": "m5-single-layer/1",
              "variety": {"sky": "kloofendal_43d_clear_puresky", "weather": "clear", "sky_kind": "clear", "roll": 3072,
                          "draw": {"scene_seed": None, "elevation": 42.9275, "azimuth": 53.8356}},
              "texture": {"path": "x/single.hdr", "sha256": "0" * 64, "width": 4096, "height": 2048, "roll": 3072}}
    assert PM.rolled_sky(record, "c000_d02", "single") == {
        "name": "kloofendal_43d_clear_puresky", "weather": "clear", "roll": 3072, "width": 4096}
    for roll in (0, 4096):
        bad = dict(record, variety=dict(record["variety"], roll=roll), texture=dict(record["texture"], roll=roll))
        with pytest.raises(ValueError, match=f"rolled by {roll} of 4096 columns"):
            PM.rolled_sky(bad, "c000_d02", "single")
    with pytest.raises(ValueError, match="draw c000_d02: its single layer's record names no sky"):
        PM.rolled_sky({"texture": record["texture"]}, "c000_d02", "single")


def test_code_files_are_the_import_closure():
    assert PM.CODE_FILES[0] == "probe_m5.py" and len(PM.CODE_FILES) == len(set(PM.CODE_FILES))
    assert set(PM.CODE_FILES) == import_closure("probe_m5.py")


def test_nothing_of_usd_or_the_engine_before_start():
    # the modules that import pxr, labels or cv2 load only after start() (ruling R3), so that main checks the plan,
    # the layers and the look probe's stage before Isaac Sim starts
    found = loaded_on_import("probe_m5", ("pxr", "omni", "isaacsim", "carb", "labels", "m5_stages", "draw_usd",
                                          "scene_usd", "site_usd", "cv2", "encode", "compare", "look_probe_stage",
                                          "people_var"))
    assert found == []


# ------------------------------------------------------------------------------------------------ the session

SITE = {"looks": {"path": "/World/Looks", "set": "look"}, "groups": {}, "dirt": {"meshes": {}},
        "settings": {"look": "realistic", "added": [], "dirt": True}}
FIGURE = "/World/Site/Browser/worker/Item_00901"
VIEWS = (dict(DOWN), dict(DOWN, z=3.2))        # the stand-in session's two views of the posed character
SKY_DOME = 2.5                                 # the sky layer's dome intensity
SKY_NAME, ROLL = "clear_sky_x", 3              # the sky layer's sky, clear, its texture rolled by 3 of 16 columns
SKY = {"name": SKY_NAME, "weather": "clear", "roll": ROLL, "width": 16}   # what the probe records of it
LABEL_READING = {"path": "rp", A.AA_ATTR: A.AA_OFF, A.AA_LIMITED_OPS: False}
# the single layer's sky (single_light.SKY), its texture rolled a quarter turn, 12 of 16 columns (3072 of 4096 on the
# real one), its dome intensity, and its fixed sun's elevation and azimuth (single_light.variety()'s on the record)
SINGLE_NAME, SINGLE_ROLL, SINGLE_DOME = "kloofendal_43d_clear_puresky", 12, 0.9364
SINGLE = {"name": SINGLE_NAME, "weather": "clear", "roll": SINGLE_ROLL, "width": 16}
SINGLE_SUN = (42.9275, 53.8356)


def sky_variety(weather="clear", roll=ROLL):
    """The fields of a sky layer record's variety (sky_var.draw_variety's) that the probe reads: a clear sky rolled by
    roll columns, or an overcast sky (sky_var never rolls one)."""
    clear = weather == "clear"
    return {"sky": SKY_NAME if clear else "overcast_sky_x", "weather": weather, "sky_kind": weather, "roll": roll,
            "sky_azimuth": 120.0 if clear else None, "draw": {"azimuth": 52.5}}


def sky_record(record, weather="clear", roll=ROLL):
    """A sky layer's record (the fixture's) with the variety of weather and the texture rolled by roll columns."""
    return dict(record, variety=sky_variety(weather, roll), texture=dict(record["texture"], roll=roll))


def rewrite_record(layer, record):
    """Put record beside layer (render_list.layer_record); an earlier record is renamed to a free .old<n> name."""
    path = RL.layer_record(layer)
    n = 1
    while os.path.lexists(f"{path}.old{n}"):
        n += 1
    if os.path.lexists(path):
        os.replace(path, f"{path}.old{n}")
    new_file(path, M5P.record_bytes(record))


def new_stage(path, scene_id, inset=False):
    """A small stage file at path (metersPerUnit 1, upAxis Z, defaultPrim World, /World's cmp:sceneId): the look
    probe's dome stage with its sky dome, or (inset) a draw's inset stage with the look variant set and the posed
    worker's figure Xform. Returns the path with forward slashes."""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.CreateAttribute("cmp:sceneId", Sdf.ValueTypeNames.String).Set(scene_id)
    if inset:
        vset = stage.DefinePrim("/World/Looks", "Scope").GetVariantSets().AddVariantSet("look")
        for value in ("browser", "realistic"):
            vset.AddVariant(value)
        vset.SetVariantSelection("realistic")
        UsdGeom.Xform.Define(stage, FIGURE)
    else:
        UsdGeom.Xform.Define(stage, look.LIGHTS_PATH)
        dome = UsdLux.DomeLight.Define(stage, look.SKY_PATH)
        dome.CreateIntensityAttr(1.0)
        dome.CreateTextureFileAttr("two_colour.hdr")
    stage.GetRootLayer().Save()
    return P.posix(str(path))


def new_layer(path, opinions=None, defined=(), hidden=()):
    """An overlay layer at path: overs with opinions ({prim: {attribute: (type, value)}}), a defined prim per (path,
    type) of defined, an over with visibility invisible per path of hidden. Returns the path with forward slashes."""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(path))
    for prim_path, attributes in (opinions or {}).items():
        spec = Sdf.CreatePrimInLayer(layer, prim_path)
        for name, (type_name, value) in attributes.items():
            Sdf.AttributeSpec(spec, name, type_name).default = value
    for prim_path, type_name in defined:
        spec = Sdf.CreatePrimInLayer(layer, prim_path)
        spec.specifier = Sdf.SpecifierDef
        if type_name:                              # the character prim is a def without a type
            spec.typeName = type_name
    for prim_path in hidden:
        spec = Sdf.CreatePrimInLayer(layer, prim_path)
        Sdf.AttributeSpec(spec, "visibility", Sdf.ValueTypeNames.Token).default = "invisible"
    if not defined and not opinions and not hidden:
        Sdf.CreatePrimInLayer(layer, "/World")
    layer.Save()
    return P.posix(str(path))


def sha_of(path):
    return P.sha256(open(path, "rb").read())


def new_file(path, data):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(str(path), "xb") as f:
        f.write(data)
    return P.posix(str(path))


def layer_entry(path):
    return {"path": path, "sha256": sha_of(path), "bytes": os.path.getsize(path)}


@pytest.fixture
def world(monkeypatch, tmp_path):
    """The synthetic inputs of a probe run of plan proto1213's second draw: the look probe's dome stage and manifest,
    the draw's sky (clear, rolled by ROLL columns), even, material and people layers with their records at
    render_list.layer_paths, the sky's rolled texture and the white dome texture, an inset stage and the draw's build
    (m5_stages.load_built and path_value replaced), and person_views replaced by two views from above. ISX_OUT and
    OUT_DIR lie in the temp folder."""
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(RF, "isaac_release", lambda: {"version": "6.2.0.0", "build": "6.2.0-test"})
    monkeypatch.setattr(RF, "versions", lambda isaac: {"python": "3", "usd": "0.25.11"})
    plan = PL.read_plan(PLAN)
    keys = [d["key"] for d in plan["draws"]]
    draw = keys[1]
    frames = [f for f in plan["frames"] if keys[f["draw"]] == draw]
    dome = new_stage(tmp_path / "look" / "dome.usda", probe_look.SCENE_ID)
    manifest = {"scene_id": probe_look.SCENE_ID, "stages": {"dome": {"usd": dome, "sha256": sha_of(dome)}},
                "views": {plate: {"stage": "dome", "plate": plate,
                                  "pose": {"x": 10.0 * k, "y": 0.0, "z": 4.0, "yaw_deg": 0.0, "pitch_deg": 0.0,
                                           "roll_deg": 0.0}} for k, plate in enumerate(NORMALS)},
                "plates": {plate: {"path": f"/World/Plates/{plate}", "normal": list(normal)}
                           for plate, normal in NORMALS.items()},
                "calibration": dict(look.calibration_record(), dome=1.0)}   # as M2 wrote it: the dome at 1
    manifest_path = new_file(tmp_path / "look" / "manifest.json", P.json_bytes(manifest))
    monkeypatch.setattr(PM, "LOOK_MANIFEST", manifest_path)
    layers = RL.layer_paths(draw)
    sky = np.full((8, 16, 3), 0.5, np.float32)
    sky[:, :4] = (2.0, 1.5, 1.0)
    texture = new_file(layers["sky"][:-len(".usda")] + ".hdr", LPS.hdr_bytes(sky))
    authored = {look.SUN_PATH: {"inputs:intensity": 2.0, "inputs:color": [1.0, 0.9, 0.8]},
                look.SKY_PATH: {"inputs:texture:file": texture, "inputs:intensity": SKY_DOME}}
    path = new_layer(layers["sky"], {look.SUN_PATH: {"inputs:intensity": (Sdf.ValueTypeNames.Float, 2.0),
                                                     "inputs:color": (Sdf.ValueTypeNames.Color3f, (1.0, 0.9, 0.8))},
                                     look.SKY_PATH: {"inputs:texture:file": (Sdf.ValueTypeNames.Asset,
                                                                             Sdf.AssetPath(texture)),
                                                     "inputs:intensity": (Sdf.ValueTypeNames.Float, SKY_DOME)}})
    records = {"sky": {"format": "m5-sky-layer/1", "layer": layer_entry(path),
                       "texture": {**layer_entry(texture), "width": 16, "height": 8, "roll": ROLL},
                       "authored": authored, "variety": sky_variety()}}
    white = new_file(os.path.join(M5P.m5_folder("layers", "even"), "white.hdr"), even_light.white_hdr(16))
    path = new_layer(layers["even"], {look.SUN_PATH: {"inputs:intensity": (Sdf.ValueTypeNames.Float, 0.0)},
                                      look.SKY_PATH: {"inputs:texture:file": (Sdf.ValueTypeNames.Asset,
                                                                              Sdf.AssetPath(white)),
                                                      "inputs:intensity": (Sdf.ValueTypeNames.Float,
                                                                           look.CALIBRATION["dome"])}})
    records["even"] = {"layer": path, "sha256": sha_of(path), "white_file": white, "white_sha256": sha_of(white),
                       "sun_path": look.SUN_PATH, "sky_path": look.SKY_PATH, "sun_intensity": 0.0,
                       "dome_intensity": look.CALIBRATION["dome"]}
    path = new_layer(layers["material"])
    records["material"] = {"layer": path, "sha256": sha_of(path), "expect": {"bindings": {}}}
    person_path = MESH.rsplit("/", 2)[0]
    path = new_layer(layers["people"], defined=[(person_path, "Xform"), (person_path + "/Character", ""),
                                                (MESH, "Mesh")], hidden=[FIGURE])
    records["people"] = {"format": "m5-people/1", "draw": draw, "layer": layer_entry(path), "path_value": {MESH: 902},
                         "hidden": [FIGURE], "people": [{"item": 901, "model": "c1", "person": person_path,
                                                         "meshes": [MESH]}], "kept": [950]}
    for name, record in records.items():
        new_file(RL.layer_record(layers[name]), M5P.record_bytes(record))
    inset = new_stage(tmp_path / "stages" / draw / "inset" / "stage.usda", P.SCENE_ID, inset=True)
    box = box_around(np.concatenate([block_points(view, (view["z"] - 1.5,)) for view in VIEWS]))
    items = [{"id": 901, "group": "browser", "kind": "worker", **box},
             {"id": 950, "group": "browser", "kind": "worker", **box_around(block_points(DOWN, (1.5,)),
                                                                            shift=(40.0, 0.0))}]
    built = {"dataset": plan["dataset"], "draw": draw, "scene_id": P.SCENE_ID, "plan_draw": plan["draws"][1],
             "build": {"path": P.posix(str(tmp_path / "stages" / draw / "build.json")), "sha256": "b" * 64},
             "site": {"content": {**SITE, "items": items}},
             "inset": {"usd": inset, "usd_sha256": sha_of(inset), "path": "manifest.json", "sha256": "c" * 64,
                       "content": {"look": "realistic",
                                   "digest_sha256": P.sha256(P.json_bytes({}))}}}

    def load_built(dataset, plan_draw, out_root=None):
        assert (dataset, plan_draw, out_root) == (plan["dataset"], plan["draws"][1], None)
        return built

    monkeypatch.setattr(M5S, "load_built", load_built)
    monkeypatch.setattr(M5S, "path_value", lambda found: {"/World/Ground": 0, "/World/Building/E0001": 2})
    monkeypatch.setattr(PM, "person_views", lambda item: [dict(view) for view in VIEWS])
    decoded = LPS.decode_hdr(open(texture, "rb").read())
    expected = PM.sky_expected(decoded, NORMALS, SKY_DOME / look.CALIBRATION["dome"])
    return types.SimpleNamespace(plan=plan, draw=draw, frame=frames[0], layers=layers, records=records,
                                 texture=texture, white=white, dome=dome, manifest=manifest_path, inset=inset,
                                 built=built, expected=expected, root=tmp_path)


def add_single(world):
    """The draw's single layer, its record and its texture single.hdr beside it, as single_light.write_layer writes
    them: the fixed sun's xformOp:rotateXYZ (90 - el, 0, az), intensity and colour, the dome reading the texture at
    SINGLE_DOME, and the record's variety, the clear sky SINGLE_NAME rolled by SINGLE_ROLL of 16 columns with the fixed
    sun as its draw. Returns (the plates' expected readings under it: sky_expected of the texture at the dome's
    radiance per texel, the record)."""
    layers = world.layers
    sky = np.full((8, 16, 3), 0.4, np.float32)
    sky[:, 6:10] = (1.0, 2.0, 3.0)             # bright at another azimuth than the sky layer's texture
    texture = new_file(os.path.join(os.path.dirname(layers["single"]), "single.hdr"), LPS.hdr_bytes(sky))
    el, az = SINGLE_SUN
    rotate = [90.0 - el, 0.0, az]
    authored = {look.SUN_PATH: {"xformOp:rotateXYZ": rotate, "inputs:intensity": 3.2935, "inputs:color": [1.0] * 3},
                look.SKY_PATH: {"inputs:texture:file": texture, "inputs:intensity": SINGLE_DOME}}
    path = new_layer(layers["single"], {
        look.SUN_PATH: {"xformOp:rotateXYZ": (Sdf.ValueTypeNames.Float3, tuple(rotate)),
                        "inputs:intensity": (Sdf.ValueTypeNames.Float, 3.2935),
                        "inputs:color": (Sdf.ValueTypeNames.Color3f, (1.0, 1.0, 1.0))},
        look.SKY_PATH: {"inputs:texture:file": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(texture)),
                        "inputs:intensity": (Sdf.ValueTypeNames.Float, SINGLE_DOME)}})
    record = {"format": "m5-single-layer/1", "layer": layer_entry(path),
              "texture": {**layer_entry(texture), "width": 16, "height": 8, "roll": SINGLE_ROLL}, "authored": authored,
              "variety": {"sky": SINGLE_NAME, "weather": "clear", "sky_kind": "clear", "roll": SINGLE_ROLL,
                          "draw": {"scene_seed": None, "elevation": el, "azimuth": az}}}
    new_file(RL.layer_record(layers["single"]), M5P.record_bytes(record))
    decoded = LPS.decode_hdr(open(texture, "rb").read())
    return PM.sky_expected(decoded, NORMALS, SINGLE_DOME / look.CALIBRATION["dome"]), record


def move_aside(*paths):
    for path in paths:
        os.replace(path, path + ".old")


class Kit:
    """Stand-ins for render_frames' and isaac_app's engine calls, logged in order. A capture is made from the camera's
    pose record: a plate of the look probe's dome stage ("sky:<plate>", "even:<plate>") fills the image with the
    plate, its HDR the plate's expected reading (the sky's, world.expected or expected, times sky_factor); a people
    view shows the posed character from above (people_capture's form); the frame of the materials probe shows the
    ground. break_at names a key whose second checked capture differs in depth."""

    def __init__(self, monkeypatch, world, sky_factor=1.0, break_at=None, expected=None):
        self.world, self.sky_factor, self.break_at = world, sky_factor, break_at
        self.expected = world.expected if expected is None else expected
        self.log, self.pose, self.checked = [], None, {}
        for name in ("open_draw", "attach_rgb", "pose_camera", "release", "capture_both", "checked_capture"):
            monkeypatch.setattr(RF, name, getattr(self, name))
        monkeypatch.setattr(A, "capture", self.label_capture)

    def open_draw(self, app, path, scene_id, first, opened, previous=None):
        self.log.append(("open", path, first["key"], previous is not None))
        opened["stage"] = Usd.Stage.Open(path)
        assert opened["stage"].GetPrimAtPath("/World").GetAttribute("cmp:sceneId").Get() == scene_id
        self.pose = first
        opened.update(after_reset={"/rtx/post/aa/op": 0}, open_s=0.5, camera="cam", render_product="rp",
                      annotators={}, attach_s=0.1, warm_up_s=[0.1, 0.1, 0.1])
        return opened

    def attach_rgb(self, opened, rgb, first):
        self.log.append(("attach_rgb", first["key"]))
        opened.update(rgb="rgbp", hdr_annotator="hdr", products={"label": "rp", "rgb": "rgbp"}, rgb_attach_s=0.2,
                      rgb_warm_up_s=[0.3, 0.3, 0.3])
        return opened

    def pose_camera(self, cam, record):
        self.log.append(("pose", record["key"]))
        self.pose = record

    def release(self, product, annotators):
        self.log.append(("release", product))
        return 0.02

    def capture(self, hdr, n=0):
        key, pose = self.pose["key"], self.pose["pose"]
        probe, _, plate = key.partition(":")
        if probe in ("sky", "even"):
            cap = {"rgba": np.zeros((8, 8, 4), np.uint8),
                   "sem": (np.full((8, 8), 1, np.uint32), {"1": {"class": "slab"}}),
                   "inst": (np.full((8, 8), 7, np.uint32), {"7": f"/World/Plates/{plate}"}),
                   "depth": np.full((8, 8), 4.0, np.float32)}
            if hdr:
                value = [v * self.sky_factor for v in self.expected[plate]] if probe == "sky" else [1.0] * 3
                cap["hdr"] = np.ones((8, 8, 4), np.float16)
                cap["hdr"][..., :3] = value
            return cap
        if probe == "people":
            enc, (ids, raw) = people_capture(pose)
            sem_ids = np.where(enc["sem"] == 12, 3, 2).astype(np.uint32)
            depth = enc["depth"] + (0.5 if key == self.break_at and n == 2 else 0.0)
            return {"rgba": np.zeros((H, W, 4), np.uint8),
                    "sem": (sem_ids, {"2": {"class": "ground"}, "3": {"class": "worker"}}),
                    "inst": (ids, {"1": "/World/Ground", "5": MESH}), "depth": depth}
        return {"rgba": np.zeros((H, W, 4), np.uint8),                 # the materials probe's frame: the ground
                "sem": (np.full((H, W), 2, np.uint32), {"2": {"class": "ground"}}),
                "inst": (np.ones((H, W), np.uint32), {"1": "/World/Ground"}), "depth": np.full((H, W), 7.0, np.float32)}

    def label_capture(self, annotators, rt_subframes=1):
        self.log.append(("settle", self.pose["key"], "label"))
        return self.capture(False)

    def capture_both(self, opened, rgb):
        self.log.append(("settle", self.pose["key"], "both"))
        return self.capture(True)

    def checked_capture(self, opened, rgb, key, usd):
        self.log.append(("checked", key, usd))
        self.checked[key, usd] = self.checked.get((key, usd), 0) + 1
        return self.capture(usd == "inset", self.checked[key, usd]), {"before_capture": {
            "render_product": dict(LABEL_READING)}}


def files_under(folder):
    return sorted(P.posix(os.path.join(root, name)) for root, _, names in os.walk(folder) for name in names)


@needs_plan
def test_load_plan_before_start(world):
    # the draw: the plan's first draw whose sky is clear and rolled and whose people layer poses a character (the
    # first draw has no layers here); the frame: the draw's first; the layers, records and textures read and checked;
    # nothing is written
    before = files_under(world.root)
    found = PM.load_plan(PLAN)
    assert (found["plan"], found["draw"], found["frame"]["key"]) == (PLAN, world.draw, world.frame["key"])
    assert found["frame"]["pose"] == world.frame["pose"] and "people layer" in found["chosen"]
    assert found["plan_sha256"] == PL.sha256(PL.plan_bytes(world.plan)) and found["dataset"] == world.plan["dataset"]
    assert {name: entry["path"] for name, entry in found["layers"].items()} == {
        name: world.layers[name] for name in ("sky", "even", "material", "people")}
    assert found["layers"]["people"]["content"] == world.records["people"]
    assert found["texture"] == {"path": world.texture, "sha256": sha_of(world.texture)}
    assert found["white"] == {"path": world.white, "sha256": sha_of(world.white)}
    assert found["look"]["stage"] == world.dome and found["look"]["scene_id"] == probe_look.SCENE_ID
    assert found["look"]["plates"]["minus_x"] == {"path": "/World/Plates/minus_x", "normal": [-1.0, 0.0, 0.0]}
    assert found["look"]["views"]["plus_y"]["x"] == 40.0
    assert found["folder"] == P.posix(os.path.join(M5P.m5_folder("records", "probe"), "run_1"))
    assert found["code"] == P.code_hashes(*PM.CODE_FILES) and found["rgb"] == RF.rgb_choice()
    given = PM.load_plan(PLAN, world.draw, "c000_f0007")
    assert given["frame"]["key"] == "c000_f0007" and given["chosen"] == "given"
    assert files_under(world.root) == before and not os.path.lexists(M5P.m5_folder("records"))


@needs_plan
def test_load_plan_takes_a_draw_with_a_clear_rolled_sky(world):
    # rule 1 reads a white plate under a rolled sky, and sky_var never rolls an overcast sky: by default the probe takes
    # the plan's first draw whose sky is clear and rolled and whose people layer poses a character, so a first draw
    # that poses a character without a sky record, under an overcast sky or under a clear sky rolled by 0 columns is
    # passed over; without such a draw it takes the first draw whose sky is clear and rolled, and without one it stops
    # before start(); the sky's name, weather and roll go into the inputs
    first = world.plan["draws"][0]["key"]
    layers = RL.layer_paths(first)
    rewrite_record(layers["people"], dict(world.records["people"], draw=first))      # it poses a character
    for weather, roll in ((None, None), ("overcast", 0), ("clear", 0)):
        if weather is not None:
            rewrite_record(layers["sky"], sky_record(world.records["sky"], weather, roll))
        found = PM.load_plan(PLAN)
        assert found["draw"] == world.draw != first and found["sky"] == found["inputs"]["sky"] == SKY
        assert found["chosen"] == ("the plan's first draw whose sky is clear and rolled and whose people layer poses "
                                   "a character")
    rewrite_record(world.layers["people"], dict(world.records["people"], people=[]))
    found = PM.load_plan(PLAN)
    assert found["draw"] == world.draw and found["chosen"] == (
        "the plan's first draw whose sky is clear and rolled (no such draw's people layer poses a character)")
    rewrite_record(world.layers["sky"], sky_record(world.records["sky"], "overcast", 0))
    with pytest.raises(SystemExit, match=f"no draw of plan {PLAN} has a clear, rolled sky"):
        PM.load_plan(PLAN)
    assert not os.path.lexists(M5P.m5_folder("records"))


@needs_plan
@pytest.mark.parametrize("case,text", [
    ("unknown_draw", "c999_d99"), ("frame_of_another_draw", "c000_f0000"), ("missing_frame", "c000_f9999"),
    ("no_layer", "even"), ("texture", "sha256"), ("authored", "texture"), ("white", "sha256"),
    ("dome", "sha256"), ("record", "not this layer's"), ("scene", "look probe"), ("orientation", "dome_rotate_xyz"),
    ("overcast", "is overcast"), ("not_rolled", "rolled by 0 of 16 columns"), ("no_weather", "weather and roll"),
    ("roll_differs", "its variety by 4"), ("kind_overcast", "kind 'overcast'")])
def test_load_plan_refuses_before_start(world, case, text):
    draw, frame = world.draw, None
    if case == "unknown_draw":
        draw = "c999_d99"
    elif case == "frame_of_another_draw":
        frame = "c000_f0000"
    elif case == "missing_frame":
        frame = "c000_f9999"
    elif case == "no_layer":
        os.replace(world.layers["even"], world.layers["even"] + ".old")
    elif case in ("texture", "white", "dome"):
        target = {"texture": world.texture, "white": world.white, "dome": world.dome}[case]
        with open(target, "ab") as f:
            f.write(b"\n")
    elif case in ("authored", "record"):
        name = "sky" if case == "authored" else "people"
        record = json.loads(open(RL.layer_record(world.layers[name]), encoding="utf-8").read())
        if case == "authored":
            record["authored"][look.SKY_PATH]["inputs:texture:file"] = world.white
        else:
            record["layer"]["sha256"] = "0" * 64
        os.replace(RL.layer_record(world.layers[name]), RL.layer_record(world.layers[name]) + ".old")
        new_file(RL.layer_record(world.layers[name]), M5P.record_bytes(record))
    elif case in ("scene", "orientation"):     # another scene, or a dome turned otherwise than look.CALIBRATION's
        manifest = json.loads(open(world.manifest, encoding="utf-8").read())
        if case == "scene":
            manifest["scene_id"] = "other"
        else:
            manifest["calibration"]["dome_rotate_xyz"] = [0.0, 0.0, 0.0]
        os.replace(world.manifest, world.manifest + ".old")
        new_file(world.manifest, P.json_bytes(manifest))
    elif case in ("overcast", "not_rolled"):   # the draw given: its sky is overcast, or clear and its texture not moved
        weather = "clear" if case == "not_rolled" else "overcast"
        rewrite_record(world.layers["sky"], sky_record(world.records["sky"], weather, 0))
    elif case in ("no_weather", "roll_differs", "kind_overcast"):
        record = dict(world.records["sky"])
        if case == "no_weather":
            del record["variety"]
        elif case == "roll_differs":
            record["variety"] = sky_variety("clear", ROLL + 1)
        else:                                  # a clear weather on a sky of the overcast kind
            record["variety"] = dict(sky_variety(), sky_kind="overcast")
        rewrite_record(world.layers["sky"], record)
    with pytest.raises(SystemExit, match=text):
        PM.load_plan(PLAN, draw, frame)
    assert not os.path.lexists(M5P.m5_folder("records"))


def opens_of(log):
    return [(path, first, previous) for kind, path, first, previous in (e for e in log if e[0] == "open")]


@needs_plan
def test_session_with_stand_ins(monkeypatch, world, capsys):
    # main checks before start(), makes the run folder and runs the session: the sky and even probes over the look
    # probe's dome stage with the rgb product, the people probe and the materials frame without the material layer
    # over [people, inset], then the materials frame with it; the record and the root layers go to
    # m5_folder("records", "probe")/run_1 and nothing else is written
    kit = Kit(monkeypatch, world)
    monkeypatch.setattr(A, "run_session", lambda run, config=None: (run("app"), 0)[1])
    before = files_under(world.root)
    assert PM.main(["--plan", PLAN]) == 0
    folder = P.posix(os.path.join(M5P.m5_folder("records", "probe"), "run_1"))
    roots = {name: f"{folder}/roots/{name}.usda" for name in ("sky", "even", "people", "materials")}
    added = sorted(set(files_under(world.root)) - set(before))
    assert added == sorted([f"{folder}/report.json"] + list(roots.values()))
    assert set(before) <= set(files_under(world.root))
    first = "people:901:0"
    assert opens_of(kit.log) == [(roots["sky"], "sky:up", False), (roots["even"], "even:up", True),
                                 (roots["people"], first, True), (roots["materials"], world.frame["key"], True)]
    layers = world.layers
    for name, sublayers in (("sky", [layers["sky"], world.dome]), ("even", [layers["even"], world.dome]),
                            ("people", [layers["people"], world.inset]),
                            ("materials", [layers["material"], layers["people"], world.inset])):
        assert list(Sdf.Layer.FindOrOpen(roots[name]).subLayerPaths) == sublayers
    assert [entry for entry in kit.log if entry[0] in ("attach_rgb", "release")] == [
        ("attach_rgb", "sky:up"), ("release", "rgbp"), ("attach_rgb", "even:up"), ("release", "rgbp")]
    checked = [entry[1] for entry in kit.log if entry[0] == "checked"]
    for probe in ("sky", "even"):                 # every plate, the first at least probe_look.DOME_SETTLE times
        assert checked.count(f"{probe}:up") == probe_look.DOME_SETTLE
        assert all(checked.count(f"{probe}:{plate}") == probe_look.SETTLE_MIN for plate in list(NORMALS)[1:])
    assert checked.count("people:901:0") == checked.count("people:901:1") == 2
    assert checked.count(world.frame["key"]) == 4                     # without and with the material layer
    report = json.loads(open(f"{folder}/report.json", encoding="utf-8").read())
    assert report["pass"] is True and report["stopped"] is None and report["error"] is None
    assert [report["checks"][n]["pass"] for n in "1234"] == [True] * 4
    assert (report["plan"]["name"], report["draw"], report["frame"]) == (PLAN, world.draw, world.frame["key"])
    sky = report["checks"]["1"]
    assert sky["plates"]["plus_x"]["expected"] == pytest.approx(world.expected["plus_x"])
    assert sky["scale"] == SKY_DOME / look.CALIBRATION["dome"] and sky["settle"]["up"]["captures"] == 5
    assert sky["sky"] == SKY == report["inputs"]["sky"] and list(sky)[:3] == ["title", "pass", "sky"]
    people = report["checks"]["3"]
    assert people["characters"]["902"]["pixels"] == 160 and people["characters"]["902"]["outside"] == 0
    assert people["posed"] == 1 and people["workers"] == [902, 951] and len(people["rows"]) == 2
    assert people["box_tol_m"] == report["settings"]["box_tol_m"] == people_var.BOX_TOL_M
    materials = report["checks"]["4"]
    assert materials["digest"]["with"] == materials["digest"]["without"] == P.sha256(P.json_bytes({}))
    assert report["rules"] == PM.RULES and report["code"] == P.code_hashes(*PM.CODE_FILES)
    assert [entry["probe"] for entry in report["opens"]] == ["sky", "even", "people", "materials"]
    assert report["opens"][3]["read_back"]["look"] == "realistic"
    assert report["opens"][2]["read_back"]["visibility"] == {FIGURE: "invisible"}
    assert report["opens"][0]["read_back"]["authored"][look.SKY_PATH]["inputs:intensity"] == SKY_DOME
    assert report["label_readings"] > 0 and report["label_readings_ok"] is True
    assert report["inputs"]["build"]["inset"] == world.inset
    out = capsys.readouterr().out
    assert "PROBE PASS" in out and out.count("CHECK ") == 4
    assert f'CHECK 1 PASS sky orientation: {{"sky": {json.dumps(SKY)}, ' in out       # at the head of the cut line
    assert f"its sky {SKY_NAME} (clear, rolled by {ROLL} of 16 columns)" in out
    assert not os.path.lexists(os.path.join(P.OUT_DIR, "LOG.md"))


@needs_plan
@pytest.mark.parametrize("case", ["sky_off", "repeat", "no_people"])
def test_session_records_a_fail_or_a_stop(monkeypatch, world, case):
    # a check that fails: the record is written with every number and the run ends with a refusal naming the check;
    # a stop (the people view's captures do not repeat): the record names it, the checks not reached fail
    if case == "no_people":
        record = dict(world.records["people"], people=[])
        path = RL.layer_record(world.layers["people"])
        os.replace(path, path + ".old")
        new_file(path, M5P.record_bytes(record))
    kit = Kit(monkeypatch, world, sky_factor=1.05 if case == "sky_off" else 1.0,
              break_at="people:901:0" if case == "repeat" else None)
    monkeypatch.setattr(A, "run_session", lambda run, config=None: (run("app"), 0)[1])
    with pytest.raises(A.Refusal) as stop:
        PM.main(["--plan", PLAN, "--draw", world.draw])
    folder = os.path.join(M5P.m5_folder("records", "probe"), "run_1")
    report = json.loads(open(os.path.join(folder, "report.json"), encoding="utf-8").read())
    passes = [report["checks"][n]["pass"] for n in "1234"]
    assert report["pass"] is False
    if case == "sky_off":
        assert passes == [False, True, True, True] and "check 1 failed" in stop.value.reason
        assert report["checks"]["1"]["plates"]["up"]["shares"] == pytest.approx([1.05] * 3, abs=2e-3)
    elif case == "repeat":
        assert stop.value.key == "people:901:0" and "differ in depth" in stop.value.reason
        assert report["stopped"] == {"key": "people:901:0", "reason": stop.value.reason}
        assert passes == [True, True, False, False]
        assert report["checks"]["3"]["reached"] is False and report["checks"]["4"]["reached"] is False
        assert not any(entry[0] == "open" and entry[2] == world.frame["key"] for entry in kit.log)
    else:
        assert passes == [True, True, False, True] and "check 3 failed" in stop.value.reason
        assert report["checks"]["3"]["posed"] == 0


@needs_plan
def test_load_plan_takes_the_single_layer(world):
    # --light single names the draw's single layer for rule 1 (design 5.12 (1)): load_plan reads it with its record and
    # texture single.hdr in place of the sky layer, takes by default the plan's first draw whose single sky is clear
    # and rolled and whose people layer poses a character, and records the light; the sky layer is then not read, while
    # --light varied, the default, still needs it; nothing is written
    expected, record = add_single(world)
    found = PM.load_plan(PLAN, light="single")
    assert (found["draw"], found["light"], found["light_layer"]) == (world.draw, "single", "single")
    assert set(found["layers"]) == {"single", "even", "material", "people"} and "people layer" in found["chosen"]
    assert found["sky"] == SINGLE == found["inputs"]["sky"]
    assert found["texture"] == {"path": record["texture"]["path"], "sha256": record["texture"]["sha256"]}
    assert found["inputs"]["light"] == {"name": "single", "layer": "single"}
    assert found["inputs"]["layers"]["single"]["record"] == RL.layer_record(world.layers["single"])
    varied = PM.load_plan(PLAN)
    assert (varied["light"], varied["light_layer"], varied["sky"], set(varied["layers"])) == (
        "varied", "sky", SKY, {"sky", "even", "material", "people"})
    assert varied["inputs"]["light"] == {"name": "varied", "layer": "sky"}
    move_aside(world.layers["sky"], RL.layer_record(world.layers["sky"]))
    assert PM.load_plan(PLAN, light="single")["draw"] == world.draw
    assert PM.load_plan(PLAN, world.draw, light="single")["chosen"] == "given"
    with pytest.raises(SystemExit, match=f"no draw of plan {PLAN} has a clear, rolled sky in its sky layer's record"):
        PM.load_plan(PLAN)
    with pytest.raises(SystemExit, match="the light is varied or single, not 'dusk'"):
        PM.load_plan(PLAN, light="dusk")
    assert not os.path.lexists(M5P.m5_folder("records"))


@needs_plan
def test_session_on_the_single_light(monkeypatch, world, capsys):
    # main with --light single: the sky probe opens [single layer, the look probe's dome stage], reads its record's
    # opinions back (the fixed sun's rotateXYZ among them) and checks every plate against predict of the single
    # layer's texture, rolled 12 of 16 columns, at its dome's radiance per texel; the sky layer is not read, rules 2
    # to 4 run as they do under the varied light, and the record names the light
    expected, record = add_single(world)
    move_aside(world.layers["sky"], RL.layer_record(world.layers["sky"]))
    kit = Kit(monkeypatch, world, expected=expected)
    monkeypatch.setattr(A, "run_session", lambda run, config=None: (run("app"), 0)[1])
    assert PM.main(["--plan", PLAN, "--light", "single"]) == 0
    folder = P.posix(os.path.join(M5P.m5_folder("records", "probe"), "run_1"))
    assert list(Sdf.Layer.FindOrOpen(f"{folder}/roots/sky.usda").subLayerPaths) == [world.layers["single"], world.dome]
    assert opens_of(kit.log)[0] == (f"{folder}/roots/sky.usda", "sky:up", False)
    report = json.loads(open(f"{folder}/report.json", encoding="utf-8").read())
    assert report["pass"] is True and [report["checks"][n]["pass"] for n in "1234"] == [True] * 4
    assert report["light"] == {"name": "single", "layer": "single"} == report["inputs"]["light"]
    sky = report["checks"]["1"]
    assert sky["sky"] == SINGLE == report["inputs"]["sky"] and list(sky)[:3] == ["title", "pass", "sky"]
    assert sky["scale"] == SINGLE_DOME / look.CALIBRATION["dome"]
    assert sky["plates"]["plus_x"]["expected"] == pytest.approx(expected["plus_x"])
    assert expected["plus_x"] != pytest.approx(world.expected["plus_x"])      # another sky than the sky layer's
    assert set(report["inputs"]["layers"]) == {"single", "even", "material", "people"}
    read_back = report["opens"][0]["read_back"]["authored"][look.SUN_PATH]
    assert read_back["xformOp:rotateXYZ"] == pytest.approx(record["authored"][look.SUN_PATH]["xformOp:rotateXYZ"],
                                                           abs=1e-4)
    assert report["opens"][0]["sublayers"] == [world.layers["single"], world.dome]
    out = capsys.readouterr().out
    assert "PROBE PASS" in out and f"its sky {SINGLE_NAME} (clear, rolled by {SINGLE_ROLL} of 16 columns)" in out
    assert "rule 1 on its single layer (--light single)" in out


@needs_plan
def test_single_light_fail_is_recorded(monkeypatch, world):
    # a plate under the single sky off by 5 %: check 1 fails under the single light as under the varied one, the record
    # is written with its numbers and the run ends with a refusal naming the check
    expected, _ = add_single(world)
    Kit(monkeypatch, world, sky_factor=1.05, expected=expected)
    monkeypatch.setattr(A, "run_session", lambda run, config=None: (run("app"), 0)[1])
    with pytest.raises(A.Refusal) as stop:
        PM.main(["--plan", PLAN, "--light", "single", "--draw", world.draw])
    report = json.loads(open(os.path.join(M5P.m5_folder("records", "probe"), "run_1", "report.json"),
                             encoding="utf-8").read())
    assert [report["checks"][n]["pass"] for n in "1234"] == [False, True, True, True] and "check 1" in stop.value.reason
    assert report["checks"]["1"]["plates"]["up"]["shares"] == pytest.approx([1.05] * 3, abs=2e-3)
    assert report["light"] == {"name": "single", "layer": "single"}


def test_check_1_names_its_sky_also_when_not_reached():
    # check 1's detail names the sky that its plates were to be read under, also when the session stopped before them
    state = PM.new_state()
    assert state["sky"] is None
    state["sky"] = dict(SKY)
    checks = PM.evaluate(state)
    assert checks[1] == (False, {"reached": False, "sky": SKY}) and checks[2] == (False, {"reached": False})
