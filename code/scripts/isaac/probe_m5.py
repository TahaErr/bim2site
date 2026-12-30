"""Isaac probes of M5 (M5 Task 14; design 5.6, 5.7, 5.8 and 5.9): the rolled sky's orientation, the even light, the
labels and boxes of the posed characters and the labels under the material layer, measured in one Isaac Sim 6.2
session before M5's data runs.

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/probe_m5.py [--plan proto1213] [--draw c000_d02]
        [--frame c000_f0010] [--light varied|single]

The pass rules (RULES) were fixed in the ledger before any probe run ("Task 14 Step 1, pass rules fixed before any
probe run"); a FAIL is recorded and goes to the user, and no rule changes after a result unless the user decides it:
rule 3's tolerance follows people_var.BOX_TOL_M, the people fit's, which the user set to 5 cm on 13 Dec 2026
(the rule's 1 mm was that constant's old value). Each check is an engine-free function of the captured
arrays that returns its verdict and its numbers:
1. sky orientation (check_sky): the six white plates of the look probe's dome stage (look_probe_stage.py, M2 Task 12:
   PLATES face up, down, +x, -x, +y and -y, apart, under a dome and no sun) under the draw's light layer each read, in
   red, green and blue, look_probe_stage.predict of that layer's rolled texture for the plate's facing times the
   radiance per texel that the dome shows, within SKY_TOL of it. The light layer is --light's (LIGHTS): the draw's sky
   layer under the varied light, the default, or its single layer under the single light (design 5.12 (1); the user
   decided on 13 Dec 2026 that the probe runs again with the same rules for the single-light sky):
   single_light.write_layer's record has sky_var.write_layer's form, and the single set's one fixed clear sky is
   rolled a quarter turn, 3072 of its 4096 columns, a roll that the rule accepts. That radiance (sky_scale) is the
   layer's dome intensity over look.CALIBRATION["dome"]: M2's probe measured that a plate reads k_dome = 1 /
   CALIBRATION["dome"] per unit of the dome's intensity, so the dome shows sky_var's radiance_scale per texel. The rule
   reads the plates under a rolled sky, so the layer's sky must be clear and rolled (rolled_sky): sky_var never rolls
   an overcast sky, whose dome also varies little with azimuth, so plates under it would test neither the roll nor the
   orientation. The check's detail starts with that sky's name, weather, roll and width ("sky").
2. even light (check_even): the same six plates, which nothing blocks, under the draw's even layer each read
   EVEN_READING (1.0) in red, green and blue within EVEN_TOL.
3. people (check_people): every posed character of the draw (the people layer's record lists them; a fallback item keeps
   M3's figure and is not posed) gives class WORKER_CODE (12) and its id + 1 in the label product of [people layer,
   inset stage], and its pixels' points lie within box_tol_m() of its box (people_var.BOX_TOL_M, the user's 5 cm), edge
   pixels apart. Each character is seen from the views of person_views; in every capture (people_row) a character's
   pixels are those where the instance product names one of its meshes, and person_findings counts those whose encoded
   value is not its id + 1 ("wrong_id") or whose class is not WORKER_CODE ("class_wrong") and, as M3's box check does
   (compare.site_frame, M3 Task 17: compare.boundary_mask's label edges, a pixel without a depth counting as outside;
   M3's compare.BOX_TOL_M of 1 mm is not taken), those off the label edges whose point, the camera's position plus the
   depth along the pixel's ray (encode.pixel_directions), lies more than box_tol_m() from its box ("outside";
   box_distance from site.json's obb, z0 and z1, the distance that people_var's fit takes with site_models.box_excess);
   such pixels on an edge are counted apart and decide nothing ("outside_edge"). A pixel of class WORKER_CODE whose
   value is no browser worker's is "unknown". The check passes when the draw poses a character, no capture's encoding
   was refused, no capture holds an unknown pixel, and over all views every posed character has a pixel, a pixel off the
   edges, no wrong id, no wrong class and no pixel outside.
4. materials (check_materials): the label product of the frame (--frame) with the material layer ([material, people,
   inset stage]) and without it ([people, inset stage]) has equal classes and values (sem and inst encoded, equal
   pixel by pixel), and draw_usd.digest of the inset stage file, taken after each of the two opens (the sha256 of its
   paths.json_bytes, the form of the stage manifest's digest_sha256), is equal; the depth and the digest against the
   build's are recorded and decide nothing.

The session (session, inside isaac_app.run_session) runs the probes in this order, each from a root layer that
render_list.root_layer writes into the run's folder (roots/<probe>.usda) with the draw's overlay layers at
render_list.layer_paths(draw) over a stage, opened with render_frames.open_draw (which releases the earlier label
product; the earlier rgb product is released first, while its stage is open) and read back before any capture: sky
[light layer (the sky layer, or the single layer under --light single), the look probe's dome stage] and even [even
layer, dome stage], each with the rgb product (render_frames.attach_rgb) and read back by render_list.read_overlays
against the layer's record (render_list.expectations: the single record's with the fixed sun's rotateXYZ); then people
[people layer, inset stage] and materials [material layer, people layer, inset stage], label product only, read back
by render_list.check_open against render_list.expectations. A plate's reading is settled_reading's: the camera at the
plate's view of the look probe's manifest, then captures (render_frames.checked_capture of both products) until two
readings in a row agree (probe_look.stable), after at least probe_look.DOME_SETTLE captures for the first plate of an
open and probe_look.SETTLE_MIN for the others and at most probe_look.SETTLE_MAX; a reading is probe_look.plate_reading
(the mean HdrColor over the plate's pixels at least probe_look.EDGE_PX from its edge). Whether a reading settled is
recorded and decides nothing. In the people open each posed character's views are captured, then the frame without
the material layer; in the materials open the frame with it. Each of these is a label frame as render_list's label
passes take it (render_list.capture_frame: the pose, render_frames.SETTLE_CAPTURES settle captures, two checked
captures that must repeat, and the stale rule between captures of differing poses), encoded through the union of
m5_stages.path_value(built) and the people record's path_value (encoded). A refusal (a read-back that differs, a
capture that does not repeat, a stale frame, an anti-aliasing setting) stops the session: the checks not reached fail
with NOT_REACHED, the record is written and the refusal ends the session with its STOP line and exit code 1; any other
error does the same with its traceback. When every check passed, the probe prints PROBE PASS and exits 0; otherwise a
refusal naming the failed checks ends it with exit code 1 after the record is written.

Before start() (load_plan) the probe reads and checks, and stops with SystemExit naming the problem: the rgb product
(render_frames.rgb_choice); the light (--light, of LIGHTS); the plan through render_list.read_plan (scripts/samedata's
plan.read_plan); the draw (--draw, or choose_draw's: the plan's first draw whose light layer's record shows a clear,
rolled sky and whose people layer's record poses a character, else its first draw whose sky is clear and rolled) and
the frame (--frame, of that draw, or its first); the draw's light, even, material and people layers and records
(overlays(light), render_list.overlay_records: each record names its layer with the layer's sha256; the sky layer is
not read under the single light); the light layer's sky, clear and rolled (rolled_sky; a draw named under an overcast
sky, or under a clear sky whose texture was not moved, stops the probe); the light layer's rolled texture (the
record's texture, which its dome reads, with its sha256) and the even layer's white texture (white_file with
white_sha256); and the look probe's manifest (LOOK_MANIFEST, look_probe_stage.py's) with its dome stage's sha256, the
dome orientation of look.CALIBRATION (the one M5's stages take and predict's column rule assumes) and a view, a path
and a normal for each plate. The run's folder, m5_paths.m5_folder("records", RECORDS)/run_<n> (n one above
the highest run there, run_folder), is made before start() (probe_look.make_run_folder), so that a failed run keeps it;
the root layers and the record, report.json (written last, also after a stop), go into it, and nothing else is written.
The draw's build is read after start() (m5_stages.load_built of the plan's draw record), since m5_stages imports pxr and
labels, which load only after start() in Isaac's environment (ruling R3), and so is rule 3's tolerance (box_tol_m),
since people_var imports pxr; at module level the probe imports only standard modules, numpy, camera, isaac_app,
m5_paths, paths, probe_look, render_frames and render_list. Reads pass paths.check_allowed and writes
paths.check_writable; nothing is deleted and no stage or layer is saved.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

import camera
import isaac_app
import m5_paths
import paths
import probe_look
import render_frames
import render_list

# probe_m5.py and every scripts/isaac module that it imports, directly or through another module (those of m5_stages,
# draw_usd, look_probe_stage, encode, compare and people_var inside the functions that use them)
CODE_FILES = ("probe_m5.py", "camera.py", "clutter.py", "compare.py", "draw_usd.py", "encode.py", "exceptions.py",
              "figures.py", "frame_ref.py", "inset.py", "isaac_app.py", "jsnum.py", "labels.py", "look.py",
              "look_probe_stage.py", "m4_paths.py", "m5_assets.py", "m5_paths.py", "m5_stages.py", "meshes.py",
              "parts.py", "paths.py", "pbr.py", "people_var.py", "probe_look.py", "raycast.py", "render_frames.py",
              "render_list.py", "scene_pkg.py", "scene_usd.py", "shapes.py", "site_extra.py", "site_models.py",
              "site_usd.py", "states.py", "traj_read.py")
DEFAULT_PLAN = "proto1213"
FORMAT = "m5-probe/1"
RECORDS = "probe"                              # m5_folder("records", RECORDS)/run_<n>: the runs
RUN_PREFIX = "run_"
ROOTS = "roots"                                # <run>/roots/<probe>.usda: the root layers of the probes
REPORT_NAME = "report.json"
LOOK_MANIFEST = probe_look.MANIFEST            # look_probe_stage.py's manifest (load_plan takes the name at call time)
DOME_ORIENTATION = ("dome_type", "dome_rotate_xyz", "dome_flip")   # look.CALIBRATION's fields that orient the dome
LOOK_STAGE = "dome"                            # the look probe's stage of the six plates, a dome and no sun
PLATES = ("up", "down", "plus_x", "minus_x", "plus_y", "minus_y")   # its plates, each with its view
# the pass rules of the ledger ("Task 14 Step 1, pass rules fixed before any probe run"), and their numbers; rule 3's
# tolerance follows people_var.BOX_TOL_M since the user's 5 cm of 13 Dec 2026 (1 mm when fixed)
RULES = {"1": "sky orientation: a white plate under a rolled sky reads look_probe_stage.predict's value within 3 %",
         "2": "even light: unblocked plates facing up, down and sideways read 1.0 within 3 %",
         "3": ("people: every posed character of one draw gives class 12 and its id + 1 in the label product, and its "
               "pixels' points lie within people_var.BOX_TOL_M (the user's 5 cm) of its box, edge pixels apart"),
         "4": ("materials: labels equal with and without the material layer on one frame (sem and inst equal), the "
               "stage's draw_usd.digest equal")}
SKY_TOL = 0.03                                 # a plate's channel within 3 % of predict's value
EVEN_TOL = 0.03
EVEN_READING = 1.0                             # what an unblocked plate reads under the even layer
WORKER_CODE = 12                               # labels.CODE["worker"]
WORKER_KIND = "worker"                         # site.json's kind of the browser's workers
# a posed character's views (person_views): turns from its facing, the camera's distance from the box's centre across
# the floor and its height above the box's middle
VIEW_TURNS_DEG = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
VIEW_DISTANCE_M = 2.5
VIEW_RISE_M = 0.4
OVERLAYS = ("sky", "even", "material", "people")       # the draw's overlay layers that the probes open (varied light)
PROBE_LAYERS = {"sky": ("sky",), "even": ("even",), "people": ("people",), "materials": ("material", "people")}
# --light: the overlay layer whose sky rule 1 reads in place of "sky" in OVERLAYS and PROBE_LAYERS: the draw's varied
# sky, or the single set's fixed one (design 5.12 (1), M5 Task 25)
LIGHTS = {"varied": "sky", "single": "single"}
DEFAULT_LIGHT = "varied"
LOOK_PROBES = ("sky", "even")                  # over the look probe's dome stage, with the rgb product
TITLES = {1: "sky orientation", 2: "even light", 3: "people", 4: "materials"}
NOT_REACHED = {"reached": False}               # the detail of a check whose captures were not taken
COUNTS = ("pixels", "off_edge", "wrong_id", "class_wrong", "outside", "outside_edge", "no_depth")


# ------------------------------------------------------------------------------------------------ the checks

def check_plates(readings: dict, expected: dict, tolerance: float) -> tuple[bool, dict]:
    """(passed, detail) of plates that must read expected: each plate of PLATES has a reading
    (probe_look.plate_reading's {"rgb", "mean", "pixels"}, None when no pixel of the plate was seen) whose red, green
    and blue each lie within tolerance (a share, probe_look.within) of expected[plate]. detail: {"tolerance", "plates":
    {plate: {"reading", "expected", "shares" (each channel's reading over its expectation), "worst" (the largest
    |share - 1|), "pixels", "pass"}}}."""
    plates = {}
    for plate in PLATES:
        found, want = readings.get(plate), [float(v) for v in expected[plate]]
        rgb = None if found is None else [float(v) for v in found["rgb"]]
        shares = None if rgb is None else [r / w if w > 0 else None for r, w in zip(rgb, want)]
        worst = None if shares is None or None in shares else max(abs(share - 1.0) for share in shares)
        plates[plate] = {"reading": rgb, "expected": want, "shares": shares, "worst": worst,
                         "pixels": None if found is None else found.get("pixels"),
                         "pass": rgb is not None and all(probe_look.within(r, w, tolerance) for r, w in zip(rgb, want))}
    return all(entry["pass"] for entry in plates.values()), {"tolerance": tolerance, "plates": plates}


def check_sky(readings: dict, expected: dict) -> tuple[bool, dict]:
    """Check 1: every plate reads its expectation (sky_expected's) within SKY_TOL in each channel (check_plates)."""
    return check_plates(readings, expected, SKY_TOL)


def check_even(readings: dict) -> tuple[bool, dict]:
    """Check 2: every plate reads EVEN_READING within EVEN_TOL in each channel (check_plates)."""
    return check_plates(readings, {plate: [EVEN_READING] * 3 for plate in PLATES}, EVEN_TOL)


def sky_scale(record: dict) -> float:
    """The radiance per texel that the sky (or single) layer's dome shows: its dome intensity (the record's authored
    inputs:intensity of look.SKY_PATH) over look.CALIBRATION["dome"], since a plate reads 1 / CALIBRATION["dome"] per
    unit of the dome's intensity (M2's look probe)."""
    import look
    return float(record["authored"][look.SKY_PATH]["inputs:intensity"]) / float(look.CALIBRATION["dome"])


def sky_expected(texture: np.ndarray, normals: dict, scale: float) -> dict:
    """{plate: [r, g, b]}: look_probe_stage.predict of the lat-long texture (float RGB, look.dome_texture's row and
    column rules) for the plate's facing, normals[plate], times scale, in the order of normals."""
    import look_probe_stage
    return {plate: [float(v) * scale for v in look_probe_stage.predict(texture, normal)]
            for plate, normal in normals.items()}


def box_tol_m() -> float:
    """Rule 3's tolerance (m): people_var.BOX_TOL_M, the people fit's, the user's 5 cm since 13 Dec 2026
    (the rule's 1 mm was that constant's old value). It is read each time a check uses it, after
    start(), since people_var imports pxr, which loads only after start() in Isaac's environment (ruling R3)."""
    import people_var
    return people_var.BOX_TOL_M


def box_distance(points, item: dict) -> np.ndarray:
    """The distance (m, float64, (n,)) of each world point of points (n, 3) from a site item's box (site.json's obb
    {"cx", "cy", "ux", "uy", "a", "b"}, z0 and z1, clutter.frame_parts' box), 0 inside: the length of the point's
    excess beyond the box along u (|u| - a), v (|v| - b) and z, as site_models.box_excess measures it in the item frame
    for people_var's fit."""
    obb = item["obb"]
    p = np.asarray(points, np.float64).reshape(-1, 3)
    dx, dy = p[:, 0] - obb["cx"], p[:, 1] - obb["cy"]
    du = np.maximum(np.abs(dx * obb["ux"] + dy * obb["uy"]) - obb["a"], 0.0)
    dv = np.maximum(np.abs(-dx * obb["uy"] + dy * obb["ux"]) - obb["b"], 0.0)
    dz = np.maximum(np.maximum(item["z0"] - p[:, 2], p[:, 2] - item["z1"]), 0.0)
    return np.sqrt(du * du + dv * dv + dz * dz)


def person_views(item: dict) -> list[dict]:
    """The camera poses of a posed character's views, one per turn of VIEW_TURNS_DEG from its facing (site.json's
    side yaw, the item frame's u), the first in front of it: the camera VIEW_DISTANCE_M across the floor from the
    centre of its box (obb cx, cy and the middle of z0 and z1) and VIEW_RISE_M above it, looking at that centre
    (look_probe_stage.view_pose)."""
    import look_probe_stage
    obb = item["obb"]
    centre = np.array([obb["cx"], obb["cy"], (item["z0"] + item["z1"]) / 2.0], np.float64)
    facing = float(item["side"]["yaw"])
    views = []
    for turn in VIEW_TURNS_DEG:
        angle = facing + math.radians(turn)
        position = centre + (VIEW_DISTANCE_M * math.cos(angle), VIEW_DISTANCE_M * math.sin(angle), VIEW_RISE_M)
        views.append(look_probe_stage.view_pose(position, centre - position))
    return views


def posed_people(site_items: list, people: dict) -> tuple[list, list]:
    """(the posed characters, the browser workers' values) of a draw from its site.json items and its people layer's
    record: [{"item", "value" (id + 1), "person", "meshes", "box" (the item's obb, z0, z1 and side)}] for each entry of
    the record's "people", in its order, and the sorted values (id + 1) of every browser worker of site.json, posed or
    kept. ValueError naming the item for an entry that names no browser worker (an added kind's item included)."""
    workers = {item["id"]: item for item in site_items
               if item.get("group") == "browser" and item.get("kind") == WORKER_KIND}
    posed = []
    for entry in people.get("people", []):
        item = workers.get(entry.get("item"))
        if item is None:
            raise ValueError(f"the people layer poses item {entry.get('item')!r}, which is no browser worker of the "
                             "draw's site.json")
        posed.append({"item": item["id"], "value": item["id"] + 1, "person": entry.get("person"),
                      "meshes": list(entry.get("meshes", [])),
                      "box": {key: item[key] for key in ("obb", "z0", "z1", "side")}})
    return posed, sorted(item_id + 1 for item_id in workers)


def encoded(cap: dict, path_value: dict) -> dict:
    """A capture as the checks compare it: {"sem": encode.encode_semantic's class codes, "inst":
    encode.encode_instance's values through path_value, "depth"}; {"refusal": encode's ValueError text} when a map
    cannot be encoded (a path outside path_value, a joined label)."""
    import encode
    try:
        return {"sem": encode.encode_semantic(*cap["sem"]), "inst": encode.encode_instance(*cap["inst"], path_value),
                "depth": np.asarray(cap["depth"])}
    except ValueError as refusal:
        return {"refusal": str(refusal)}


def person_findings(sem, inst, raw_inst: tuple, depth, pose: dict, person: dict, edges=None) -> dict:
    """One posed character in one capture (module docstring, check 3) from the encoded class codes sem and values
    inst, the instance product raw_inst (ids, idToLabels), the depth (m along the optical axis) and the camera's pose:
    its pixels are those whose instance path is one of person["meshes"]. {"pixels", "off_edge" (those off the label
    edges, edges or compare.boundary_mask(inst, sem)), "wrong_id" (value not person["value"]), "class_wrong" (class not
    WORKER_CODE), "outside" (off-edge pixels whose point lies more than box_tol_m() from person["box"] (box_distance)
    or that have no depth), "outside_edge" (such pixels on an edge), "no_depth", "excess_max_mm" (the largest distance
    of an off-edge pixel with a depth, None without one)}."""
    import encode
    sem, inst = np.asarray(sem), np.asarray(inst)
    ids, id_to_labels = raw_inst
    meshes = set(person["meshes"])
    wanted = sorted(int(key) for key, path in id_to_labels.items() if path in meshes)
    rows, cols = np.nonzero(np.isin(np.asarray(ids), wanted))
    if edges is None:
        import compare
        edges = compare.boundary_mask(inst, sem)
    z = np.asarray(depth, np.float64)[rows, cols]
    valid = np.isfinite(z) & (z > 0)
    origin = camera.usd_camera_matrix(pose)[3, :3]
    points = origin + np.where(valid, z, 0.0)[:, None] * encode.pixel_directions(pose, rows, cols)
    excess = np.full(len(z), np.inf)
    if valid.any():
        excess[valid] = box_distance(points[valid], person["box"])
    edge = np.asarray(edges)[rows, cols]
    out = excess > box_tol_m()
    measured = valid & ~edge
    return {"pixels": int(len(z)), "off_edge": int(np.count_nonzero(~edge)),
            "wrong_id": int(np.count_nonzero(inst[rows, cols] != person["value"])),
            "class_wrong": int(np.count_nonzero(sem[rows, cols] != WORKER_CODE)),
            "outside": int(np.count_nonzero(out & ~edge)), "outside_edge": int(np.count_nonzero(out & edge)),
            "no_depth": int(np.count_nonzero(~valid)),
            "excess_max_mm": float(excess[measured].max()) * 1000.0 if measured.any() else None}


def unknown_workers(sem, inst, worker_values) -> int:
    """The pixels of class WORKER_CODE whose value is none of worker_values (the browser workers' id + 1)."""
    sem, inst = np.asarray(sem), np.asarray(inst)
    return int(np.count_nonzero((sem == WORKER_CODE) & ~np.isin(inst, list(worker_values))))


def people_row(enc: dict, raw_inst, pose: dict, posed: list, worker_values) -> dict:
    """One capture of the people probe: {"refusal": encoded's refusal or None, "unknown" (unknown_workers, None after
    a refusal), "findings": {str(value): person_findings} for every posed character (posed_people's)}, the label edges
    taken once (compare.boundary_mask of the encoded values and classes)."""
    if "refusal" in enc:
        return {"refusal": enc["refusal"], "unknown": None, "findings": {}}
    import compare
    edges = compare.boundary_mask(enc["inst"], enc["sem"])
    return {"refusal": None, "unknown": unknown_workers(enc["sem"], enc["inst"], worker_values),
            "findings": {str(person["value"]): person_findings(enc["sem"], enc["inst"], raw_inst, enc["depth"], pose,
                                                               person, edges) for person in posed}}


def check_people(rows: list, posed: list) -> tuple[bool, dict]:
    """Check 3 from the captures' rows (people_row's, with their "key") and the posed characters: each character's
    COUNTS summed over the rows, "views" (the rows that show it) and "excess_max_mm" (the largest), and "pass" when it
    has a pixel and an off-edge pixel and no wrong id, wrong class or pixel outside; it passes when there is a posed
    character, every one passes, no row's encoding was refused and no row holds an unknown pixel. detail: {"posed",
    "characters" ({str(value): totals}), "unknown", "refused" (the keys of the refused rows), "views", "box_tol_m"
    (box_tol_m()), "worker_code", "rows"}."""
    characters = {}
    for person in posed:
        value = str(person["value"])
        found = [row["findings"][value] for row in rows if value in (row.get("findings") or {})]
        total = {name: sum(entry[name] for entry in found) for name in COUNTS}
        excess = [entry["excess_max_mm"] for entry in found if entry["excess_max_mm"] is not None]
        total.update(item=person["item"], value=person["value"], views=sum(1 for entry in found if entry["pixels"]),
                     excess_max_mm=max(excess) if excess else None)
        total["pass"] = (total["pixels"] > 0 and total["off_edge"] > 0 and total["wrong_id"] == 0
                         and total["class_wrong"] == 0 and total["outside"] == 0)
        characters[value] = total
    refused = [row.get("key") for row in rows if row.get("refusal")]
    unknown = sum(row.get("unknown") or 0 for row in rows)
    passed = bool(posed) and not refused and unknown == 0 and all(c["pass"] for c in characters.values())
    return passed, {"posed": len(posed), "characters": characters, "unknown": unknown, "refused": refused,
                    "views": len(rows), "box_tol_m": box_tol_m(), "worker_code": WORKER_CODE, "rows": rows}


def check_materials(with_layer: dict, without: dict, digests: dict) -> tuple[bool, dict]:
    """Check 4 from the frame's encoded captures with and without the material layer (encoded's) and digests
    ({"with", "without": the inset stage's draw_usd.digest sha256 after each open, "build": the stage manifest's
    digest_sha256}): it passes when neither encoding was refused, sem and inst are equal pixel by pixel
    (probe_look.differing: 0 values differ) and the two digests are equal. detail: {"digest", "digest_equal",
    "digest_is_the_build" (recorded only), "refusal" ({name: text} or None), "sem_differ", "inst_differ" and
    "depth_differ" (-1 for other shapes or types; the depth decides nothing), "pixels"}."""
    detail = {"digest": dict(digests),
              "digest_equal": digests.get("with") is not None and digests.get("with") == digests.get("without"),
              "digest_is_the_build": digests.get("with") is not None and digests.get("with") == digests.get("build")}
    refusal = {name: enc["refusal"] for name, enc in (("with", with_layer), ("without", without)) if "refusal" in enc}
    if refusal:
        return False, {**detail, "refusal": refusal}
    counts = {f"{part}_differ": probe_look.differing(with_layer[part], without[part])
              for part in ("sem", "inst", "depth")}
    passed = counts["sem_differ"] == 0 and counts["inst_differ"] == 0 and detail["digest_equal"]
    return passed, {**detail, "refusal": None, **counts, "pixels": int(np.asarray(without["sem"]).size)}


# ------------------------------------------------------------------------------------------------ before start()

def _name(text: str) -> str:
    """--plan, --draw and --frame: a name that m5_paths.check_name accepts (argparse.ArgumentTypeError otherwise)."""
    try:
        return m5_paths.check_name(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """--plan NAME (DEFAULT_PLAN when not given), --draw KEY and --frame KEY (load_plan's defaults when not given) and
    --light varied|single (DEFAULT_LIGHT when not given: the layer whose sky rule 1 reads, LIGHTS)."""
    ap = argparse.ArgumentParser(description="Isaac probes of M5: the rolled sky's orientation, the even light, the "
                                             "posed characters' labels and boxes and the labels under the material "
                                             "layer, recorded in work/out/isaac/m5/records/probe/run_<n>/report.json.")
    ap.add_argument("--plan", default=DEFAULT_PLAN, type=_name, help="a plan of work/out/samedata/plans")
    ap.add_argument("--draw", default=None, type=_name, help="the plan's draw to probe, whose sky must be clear and "
                                                             "rolled (default: the first such draw whose people layer "
                                                             "poses a character)")
    ap.add_argument("--frame", default=None, type=_name, help="the draw's frame of the materials probe (default: its "
                                                              "first)")
    ap.add_argument("--light", default=DEFAULT_LIGHT, choices=tuple(LIGHTS),
                    help="rule 1 on the draw's sky layer (varied, the default) or on its single layer (single: the "
                         "single set's fixed sky, design 5.12)")
    return ap.parse_args(argv)


def check_light(light) -> str:
    """light once it names one of LIGHTS (varied or single); ValueError otherwise."""
    if not isinstance(light, str) or light not in LIGHTS:
        raise ValueError(f"the light is {' or '.join(LIGHTS)}, not {light!r}")
    return light


def light_names(names, light: str = DEFAULT_LIGHT) -> tuple:
    """The overlay layer names names with the sky layer replaced by the light's layer (LIGHTS: the sky layer under the
    varied light, the single layer under the single light); ValueError for a light that check_light refuses."""
    layer = LIGHTS[check_light(light)]
    return tuple(layer if name == "sky" else name for name in names)


def overlays(light: str = DEFAULT_LIGHT) -> tuple:
    """The draw's overlay layers that the probes open under the light: light_names of OVERLAYS."""
    return light_names(OVERLAYS, light)


def run_folder(root: str) -> str:
    """root/run_<n> (absolute, forward slashes), n one above the highest n among the entries of root named run_<n>,
    alone or followed by a dot (a renamed run), and 1 when there is none or root does not exist; root is listed
    through paths.check_allowed. A gap is never filled, so a run folder is never reused."""
    names = os.listdir(paths.check_allowed(root)) if os.path.isdir(paths.check_allowed(root)) else []
    found = [int(match.group(1)) for match in (re.match(rf"{RUN_PREFIX}(\d+)(?:\.|$)", name) for name in names)
             if match]
    return paths.posix(os.path.join(root, f"{RUN_PREFIX}{max(found, default=0) + 1}"))


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def rolled_sky(record: dict, draw: str, layer: str = "sky") -> dict:
    """{"name", "weather", "roll", "width"} of the sky that the draw's light layer layer shows ("sky", or "single"
    under the single light), from the layer's record (sky_var.write_layer's form, which single_light.write_layer's
    keeps: "variety", the draw's sky_var.draw_variety or the single set's fixed one, and "texture", the rolled texture
    with its roll and width), once that sky is clear and rolled, as rule 1 needs (a white plate under a rolled sky):
    the variety's weather and the sky's kind are "clear", since sky_var never rolls an overcast sky, and the texture's
    columns were moved by its roll, the variety's, with 0 < roll < width (the single set's quarter turn, 3072 of 4096
    columns, is one). ValueError naming the draw otherwise."""
    variety, texture = record.get("variety"), record.get("texture")
    if not (isinstance(variety, dict) and isinstance(texture, dict) and isinstance(variety.get("sky"), str)
            and isinstance(variety.get("weather"), str) and _count(variety.get("roll"))
            and _count(texture.get("roll")) and _count(texture.get("width")) and texture["width"] > 0):
        raise ValueError(f"draw {draw}: its {layer} layer's record names no sky with its weather and roll "
                         "(sky_var.write_layer's variety and texture)")
    sky = {"name": variety["sky"], "weather": variety["weather"], "roll": texture["roll"], "width": texture["width"]}
    if sky["weather"] != "clear" or variety.get("sky_kind") != "clear":
        raise ValueError(f"draw {draw}: its sky {sky['name']} is {sky['weather']} (a sky of the kind "
                         f"{variety.get('sky_kind')!r}, rolled by {sky['roll']} columns), and rule 1 reads a white "
                         "plate under a rolled sky, which sky_var never makes of an overcast sky; probe a draw whose "
                         "sky is clear and rolled")
    if variety["roll"] != sky["roll"]:
        raise ValueError(f"draw {draw}: its {layer} layer's record rolls the texture by {sky['roll']} columns and its "
                         f"variety by {variety['roll']}")
    if not 0 < sky["roll"] < sky["width"]:
        raise ValueError(f"draw {draw}: its clear sky {sky['name']} is rolled by {sky['roll']} of {sky['width']} "
                         f"columns, and rule 1 reads a white plate under a rolled sky (a roll of 1 to "
                         f"{sky['width'] - 1} columns)")
    return sky


def _record_of(layer: str) -> dict | None:
    """The JSON object of an overlay layer's record (render_list.layer_record), None when the file is missing or holds
    no object; ValueError for a file that is not valid JSON."""
    record = render_list.layer_record(layer)
    if not os.path.isfile(paths.check_allowed(record)):
        return None
    content = paths.read_json(record)
    return content if isinstance(content, dict) else None


def choose_draw(plan: dict, draw: str | None, light: str = DEFAULT_LIGHT) -> tuple[dict, str]:
    """(the plan's draw record, how it was chosen): the draw named (load_plan refuses it unless its sky is clear and
    rolled), or the plan's first draw whose light layer's record (LIGHTS[light] of render_list.layer_paths: the sky
    layer, or the single layer under the single light; read when it exists) shows a clear, rolled sky (rolled_sky) and
    whose people layer's record lists a posed character, else the plan's first draw whose sky is clear and rolled
    (check 3 then fails, as for any draw that poses nobody). ValueError for a draw that the plan lacks, for a light
    that check_light refuses and, without a draw named, when no draw's sky is clear and rolled."""
    layer = LIGHTS[check_light(light)]
    if draw is not None:
        found = next((d for d in plan["draws"] if d["key"] == draw), None)
        if found is None:
            raise ValueError(f"plan {plan['name']} has no draw {draw}")
        return found, "given"
    rolled = []
    for entry in plan["draws"]:
        layers = render_list.layer_paths(entry["key"])
        sky = _record_of(layers[layer])
        try:
            rolled_sky(sky or {}, entry["key"], layer)
        except ValueError:
            continue
        people = _record_of(layers["people"])
        if people is not None and people.get("people"):
            return entry, "the plan's first draw whose sky is clear and rolled and whose people layer poses a character"
        rolled.append(entry)
    if rolled:
        return rolled[0], ("the plan's first draw whose sky is clear and rolled (no such draw's people layer poses a "
                           "character)")
    raise ValueError(f"no draw of plan {plan['name']} has a clear, rolled sky in its {layer} layer's record "
                     "(render_list.layer_paths), and rule 1 reads a white plate under a rolled sky; the overlay layers "
                     "and their records are written by m5_layers.py (M5 Tasks 20 and 25)")


def choose_frame(plan: dict, draw: str, frame: str | None) -> dict:
    """{"key", "pose", "camera_storey", "source", "kind"} of the plan's frame named, or of the draw's first frame in
    the plan; ValueError for a frame that the plan lacks or that belongs to another draw."""
    keys = [d["key"] for d in plan["draws"]]
    if frame is None:
        found = next(f for f in plan["frames"] if keys[f["draw"]] == draw)
    else:
        found = next((f for f in plan["frames"] if f["key"] == frame), None)
        if found is None:
            raise ValueError(f"plan {plan['name']} has no frame {frame}")
        if keys[found["draw"]] != draw:
            raise ValueError(f"frame {frame} belongs to draw {keys[found['draw']]}, not to {draw}")
    return {"key": found["key"], "pose": dict(found["pose"]), "camera_storey": found.get("camera_storey"),
            "source": found.get("source"), "kind": found.get("kind")}


def _check_file(path: str, sha256: str, what: str) -> None:
    """ValueError naming what unless the file at path (read through paths.read_bytes) has the sha256 given;
    FileNotFoundError when it is missing."""
    found = paths.sha256(paths.read_bytes(path))
    if found != sha256:
        raise ValueError(f"{what} {paths.posix(path)} has the sha256 {found}, not its record's {sha256}")


def _same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def sky_texture(record: dict, layer: str = "sky") -> dict:
    """{"path", "sha256"} of the light layer layer's rolled texture (its record's "texture", sky_var.write_layer's or
    single_light.write_layer's), once the layer's dome reads that file (the record's authored inputs:texture:file) and
    the file has the sha256 recorded; ValueError otherwise."""
    import look
    texture = record.get("texture")
    if not (isinstance(texture, dict) and isinstance(texture.get("path"), str)
            and isinstance(texture.get("sha256"), str)):
        raise ValueError(f"the {layer} layer's record names no rolled texture with its path and sha256")
    named = ((record.get("authored") or {}).get(look.SKY_PATH) or {}).get("inputs:texture:file")
    if not (isinstance(named, str) and _same_file(named, texture["path"])):
        raise ValueError(f"the {layer} layer's dome reads the texture {named!r}, not its record's rolled texture "
                         f"{texture['path']}")
    _check_file(texture["path"], texture["sha256"], f"the {layer} layer's rolled texture")
    return {"path": paths.posix(texture["path"]), "sha256": texture["sha256"]}


def white_texture(record: dict) -> dict:
    """{"path", "sha256"} of the even layer's white dome texture (its record's white_file and white_sha256,
    even_light.write_layer's), once the file has that sha256; ValueError otherwise."""
    white, digest = record.get("white_file"), record.get("white_sha256")
    if not (isinstance(white, str) and isinstance(digest, str)):
        raise ValueError("the even layer's record names no white_file with its white_sha256")
    _check_file(white, digest, "the even layer's white texture")
    return {"path": paths.posix(white), "sha256": digest}


def load_look(manifest_path: str) -> dict:
    """The look probe's stage of the plates from its manifest (look_probe_stage.py's): {"manifest",
    "manifest_sha256", "stage" (LOOK_STAGE's file), "stage_sha256", "scene_id", "views" ({plate: pose}), "plates"
    ({plate: {"path", "normal"}})}. ValueError when the manifest is not the look probe's, when the calibration that it
    was written with turns the dome otherwise than look.CALIBRATION (DOME_ORIENTATION: the orientation of M5's stages
    and of predict's column rule), when the stage file does not have the manifest's sha256 or when a plate of PLATES
    lacks its view on that stage, its path or its normal."""
    import look
    data = paths.read_bytes(manifest_path)
    manifest = paths.decode_json(data, manifest_path)
    shown = paths.posix(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("scene_id") != probe_look.SCENE_ID:
        raise ValueError(f"{shown} is not a manifest of the look probe's stages (look_probe_stage.py)")
    written = manifest.get("calibration") if isinstance(manifest.get("calibration"), dict) else {}
    measured = look.calibration_record()
    turned = [name for name in DOME_ORIENTATION if written.get(name) != measured[name]]
    if turned:
        raise ValueError(f"{shown}: its stages were written with the dome's {', '.join(turned)} "
                         f"{[written.get(name) for name in turned]}, not look.CALIBRATION's "
                         f"{[measured[name] for name in turned]}")
    stage = (manifest.get("stages") or {}).get(LOOK_STAGE)
    if not (isinstance(stage, dict) and isinstance(stage.get("usd"), str) and isinstance(stage.get("sha256"), str)):
        raise ValueError(f"{shown} names no {LOOK_STAGE} stage with its sha256")
    _check_file(stage["usd"], stage["sha256"], f"the look probe's {LOOK_STAGE} stage")
    views, plates = manifest.get("views") or {}, manifest.get("plates") or {}
    for plate in PLATES:
        view, entry = views.get(plate), plates.get(plate)
        if not (isinstance(view, dict) and view.get("stage") == LOOK_STAGE and view.get("plate") == plate
                and isinstance(view.get("pose"), dict) and isinstance(entry, dict)
                and isinstance(entry.get("path"), str) and isinstance(entry.get("normal"), list)):
            raise ValueError(f"{shown} holds no view of the plate {plate} on its {LOOK_STAGE} stage with the plate's "
                             "path and normal")
    return {"manifest": shown, "manifest_sha256": paths.sha256(data), "stage": paths.posix(stage["usd"]),
            "stage_sha256": stage["sha256"], "scene_id": probe_look.SCENE_ID,
            "views": {plate: dict(views[plate]["pose"]) for plate in PLATES},
            "plates": {plate: {"path": plates[plate]["path"], "normal": [float(v) for v in plates[plate]["normal"]]}
                       for plate in PLATES}}


def load_plan(plan_name: str = DEFAULT_PLAN, draw: str | None = None, frame: str | None = None,
              manifest_path: str | None = None, light: str = DEFAULT_LIGHT) -> dict:
    """Everything the session needs, read and checked before start() (module docstring); SystemExit names the first
    problem. Returns {"plan", "plan_sha256", "dataset", "draw", "plan_draw" (the plan's draw record), "frame"
    (choose_frame's), "chosen", "light" (check_light's: the --light), "light_layer" (LIGHTS[light]: the layer whose sky
    rule 1 reads), "layers" (render_list.overlay_records of overlays(light)), "sky" (rolled_sky's, of the light layer's
    record), "texture" (sky_texture's), "white" (white_texture's), "look" (load_look's, of manifest_path or
    LOOK_MANIFEST), "inputs" (the paths and sha256 of what was read, the light and the sky), "folder" (run_folder of
    m5_folder("records", RECORDS)), "code" (paths.code_hashes of CODE_FILES), "isaac" (render_frames.isaac_release()),
    "rgb" (render_frames.rgb_choice())}. Nothing is written."""
    rgb = render_frames.rgb_choice()
    try:
        layer = LIGHTS[check_light(light)]
        plan, plan_sha256 = render_list.read_plan(plan_name)
        plan_draw, chosen = choose_draw(plan, draw, light)
        key = plan_draw["key"]
        record = choose_frame(plan, key, frame)
        layers = render_list.overlay_records(key, overlays(light))
        sky = rolled_sky(layers[layer]["content"], key, layer)
        texture, white = sky_texture(layers[layer]["content"], layer), white_texture(layers["even"]["content"])
        look_stage = load_look(LOOK_MANIFEST if manifest_path is None else manifest_path)
    except (ValueError, OSError) as error:
        raise SystemExit(f"probe_m5 stopped before start(): {error}") from None
    inputs = {"plan": {"name": plan_name, "sha256": plan_sha256}, "light": {"name": light, "layer": layer},
              "layers": {name: {field: entry[field] for field in ("path", "sha256", "record", "record_sha256")}
                         for name, entry in layers.items()},
              "sky": sky, "sky_texture": texture, "white_texture": white,
              "look": {field: look_stage[field] for field in ("manifest", "manifest_sha256", "stage", "stage_sha256")}}
    return {"plan": plan_name, "plan_sha256": plan_sha256, "dataset": plan["dataset"], "draw": key,
            "plan_draw": plan_draw, "frame": record, "chosen": chosen, "light": light, "light_layer": layer,
            "layers": layers, "sky": sky, "texture": texture, "white": white, "look": look_stage, "inputs": inputs,
            "folder": run_folder(m5_paths.m5_folder("records", RECORDS)), "code": paths.code_hashes(*CODE_FILES),
            "isaac": render_frames.isaac_release(), "rgb": rgb}


# ------------------------------------------------------------------------------------------------ the session

def new_state() -> dict:
    """The record that the session fills as it goes and the checks read: "sky" (the sky of check 1, rolled_sky's),
    "opens", "build", "scale", "expected", "readings" ({probe: {plate: settled_reading's}}), "posed", "workers",
    "people" (the rows of the people views), "materials" ({"without", "with": {"enc", "digest", "seconds"}}), "log"
    (the label product's readings before each checked capture) and "reached" (the probes whose captures were all
    taken)."""
    return {"sky": None, "opens": [], "build": None, "scale": None, "expected": {}, "readings": {}, "posed": [],
            "workers": [], "people": [], "materials": {}, "log": [], "reached": set()}


def settled_reading(opened: dict, rgb: dict, record: dict, path: str, state: dict, minimum: int) -> dict:
    """A plate's settled reading with the camera at record's pose ({"key", "pose"}): captures, each a
    render_frames.checked_capture of both products (the label product's reading goes into state["log"]), until two
    readings in a row agree (probe_look.stable) after at least minimum captures and at most probe_look.SETTLE_MAX;
    {"reading": the last probe_look.plate_reading of the plate's prim at path, "captures", "settled", "means"}."""
    render_frames.pose_camera(opened["camera"], record)
    readings = []
    for n in range(1, probe_look.SETTLE_MAX + 1):
        cap, found = render_frames.checked_capture(opened, rgb, record["key"], "inset")
        state["log"].append(found["before_capture"]["render_product"])
        readings.append(probe_look.plate_reading(cap, path))
        if n >= minimum and probe_look.stable(readings[-2] if n > 1 else None, readings[-1]):
            break
    return {"reading": readings[-1], "captures": len(readings),
            "settled": len(readings) > 1 and probe_look.stable(readings[-2], readings[-1]),
            "means": [None if reading is None else reading["mean"] for reading in readings]}


def look_read_back(stage, authored: dict, sublayers: list, key: str) -> dict:
    """The read-back of a look probe's open stage: render_list.read_overlays of authored (the layer's record's
    opinions) and of the stage metadata (render_list.STAGE_METADATA), and the root layer's sublayers as authored;
    isaac_app.Refusal with key naming every difference (render_list.overlay_difference, sublayers other than
    sublayers)."""
    expect = {"authored": authored, "prims": [], "stage": dict(render_list.STAGE_METADATA)}
    found = render_list.read_overlays(stage, expect)
    stack = [str(path) for path in stage.GetRootLayer().subLayerPaths]
    differ = [text for text in (render_list.overlay_difference(found, expect),) if text is not None]
    if stack != list(sublayers):
        differ.append(f"the root layer's sublayers read {stack}, not {list(sublayers)}")
    if differ:
        raise isaac_app.Refusal("; ".join(differ), key)
    return {**found, "sublayers": stack}


def open_probe(app, plan: dict, built: dict, probe: str, first: dict, current: dict | None, state: dict) -> dict:
    """One probe's open (module docstring): its root layer written by render_list.root_layer into the run folder's
    ROOTS, current's rgb product released, render_frames.open_draw of the root layer with the camera at first (which
    releases current's label product), the read-back (look_read_back, or render_list.check_open against
    render_list.expectations of the probe's layer records) and, for a look probe, render_frames.attach_rgb. The probe's
    layers are PROBE_LAYERS' under plan's light (light_names: the sky probe opens the single layer under the single
    light). Its record, filled whether it finished or a refusal stopped it, goes into state["opens"].
    isaac_app.Refusal with first's key for records whose expectations cannot be made and a root layer that cannot be
    written. Returns the open (open_draw's)."""
    names = light_names(PROBE_LAYERS[probe], plan["light"])
    overlays = [plan["layers"][name]["path"] for name in names]
    looking = probe in LOOK_PROBES
    stage = plan["look"]["stage"] if looking else paths.posix(built["inset"]["usd"])
    record = {"probe": probe, "first": first["key"], "root": None, "sublayers": overlays + [stage]}
    state["opens"].append(record)
    try:
        expect = render_list.expectations(built, {name: plan["layers"][name]["content"] for name in names})
        record["root"] = render_list.root_layer(os.path.join(plan["folder"], ROOTS, probe + ".usda"), stage, overlays)
    except (ValueError, OSError) as error:
        raise isaac_app.Refusal(f"the {probe} probe: {error}", first["key"]) from error
    if current is not None and "rgb" in current:      # released while its stage is open, as the label product
        record["rgb_release_s"] = render_frames.release(current["rgb"], {"hdr": current["hdr_annotator"]})
    opened: dict = {}
    try:
        render_frames.open_draw(app, record["root"], plan["look"]["scene_id"] if looking else built["scene_id"], first,
                                opened, current)
        if looking:
            record["read_back"] = look_read_back(opened["stage"], expect["authored"], record["sublayers"], first["key"])
            render_frames.attach_rgb(opened, plan["rgb"], first)
        else:
            record["read_back"] = render_list.check_open(opened["stage"], expect, record["sublayers"], first["key"])
    finally:
        record.update({name: opened[name] for name in render_list.TIMING_FIELDS if name in opened})
    return opened


def stage_digest(stage_path: str) -> str:
    """The sha256 of paths.json_bytes of draw_usd.digest(stage_path), the form of a stage manifest's digest_sha256."""
    import draw_usd
    return paths.sha256(paths.json_bytes(draw_usd.digest(stage_path)))


def label_frame(opened: dict, record: dict, previous: dict | None, state: dict) -> dict:
    """render_list.capture_frame of a label frame at record ({"key", "pose"}) after previous ({"pose", "kept"} of the
    session's previous label frame, None for the first); the label product's reading before the kept capture goes into
    state["log"]."""
    result = render_list.capture_frame(opened, record, False, None, previous)
    state["log"].append(result["readings"]["before_capture"]["render_product"])
    return result


def session(app, plan: dict, state: dict) -> None:
    """Everything that Isaac Sim renders (module docstring), filled into state as it goes, so that a refusal leaves
    what was done: first the sky of check 1 (load_plan's, clear and rolled); the draw's build (m5_stages.load_built,
    path_value), the posed characters (posed_people) and the sky probe's expectations (sky_expected of the light
    layer's rolled texture, read once more and checked against its sha256, at its dome's radiance per texel,
    sky_scale); the sky and even probes' plate readings; the people
    probe's views (person_views) and the frame without the material layer; the frame with it. isaac_app.Refusal for a
    build that load_built refuses, a people record that the build does not hold and a texture that changed since
    load_plan."""
    import look_probe_stage
    import m5_stages
    state["sky"] = dict(plan["sky"])
    people = plan["layers"]["people"]["content"]
    try:
        built = m5_stages.load_built(plan["dataset"], plan["plan_draw"])
        values = m5_stages.path_value(built)
        posed, workers = posed_people(built["site"]["content"]["items"], people)
    except ValueError as error:
        raise isaac_app.Refusal(f"draw {plan['draw']}: {error}") from error
    shared = sorted(set(values) & set(people.get("path_value", {})))
    if shared:
        raise isaac_app.Refusal(f"draw {plan['draw']}: its build and its people layer's record both name the paths "
                                f"{', '.join(shared[:5])}")
    path_value = {**values, **people.get("path_value", {})}
    state["build"] = {"path": built["build"]["path"], "sha256": built["build"]["sha256"],
                      "inset": paths.posix(built["inset"]["usd"]), "inset_sha256": built["inset"]["usd_sha256"],
                      "digest_sha256": built["inset"]["content"].get("digest_sha256")}
    state["posed"], state["workers"] = posed, workers
    data = paths.read_bytes(plan["texture"]["path"])
    if paths.sha256(data) != plan["texture"]["sha256"]:
        raise isaac_app.Refusal(f"{plan['texture']['path']} changed after the probe was planned")
    state["scale"] = sky_scale(plan["layers"][plan["light_layer"]]["content"])
    state["expected"]["sky"] = sky_expected(look_probe_stage.decode_hdr(data),
                                            {plate: plan["look"]["plates"][plate]["normal"] for plate in PLATES},
                                            state["scale"])
    current = None
    for probe in LOOK_PROBES:
        records = [{"key": f"{probe}:{plate}", "pose": plan["look"]["views"][plate]} for plate in PLATES]
        current = open_probe(app, plan, built, probe, records[0], current, state)
        state["readings"][probe] = {}
        for i, (plate, record) in enumerate(zip(PLATES, records)):
            state["readings"][probe][plate] = settled_reading(
                current, plan["rgb"], record, plan["look"]["plates"][plate]["path"], state,
                probe_look.DOME_SETTLE if i == 0 else probe_look.SETTLE_MIN)
        state["reached"].add(probe)
    frame = {"key": plan["frame"]["key"], "pose": plan["frame"]["pose"]}
    views = [(person, k, {"key": f"people:{person['item']}:{k}", "pose": pose})
             for person in posed for k, pose in enumerate(person_views(person["box"]))]
    current = open_probe(app, plan, built, "people", views[0][2] if views else frame, current, state)
    previous = None
    for person, k, record in views:
        result = label_frame(current, record, previous, state)
        previous = {"pose": record["pose"], "kept": result["kept"]}
        state["people"].append({"key": record["key"], "item": person["item"], "view": k, "pose": record["pose"],
                                "seconds": result["seconds"], "settle": result["settle"]["labels"],
                                **people_row(encoded(result["kept"], path_value), result["kept"]["inst"],
                                             record["pose"], posed, workers)})
    state["reached"].add("people")
    for name, probe in (("without", None), ("with", "materials")):
        if probe is not None:
            current = open_probe(app, plan, built, probe, frame, current, state)
        result = label_frame(current, frame, previous, state)
        previous = {"pose": frame["pose"], "kept": result["kept"]}
        state["materials"][name] = {"enc": encoded(result["kept"], path_value),
                                    "digest": stage_digest(built["inset"]["usd"]), "seconds": result["seconds"]}
    state["reached"].add("materials")


def _plates_detail(state: dict, probe: str) -> tuple[bool, dict]:
    """A look probe's check of its settled readings (check_sky against the sky's expectations, with the scale, or
    check_even), with each plate's settling ("captures", "settled", "means") added to the detail; NOT_REACHED when the
    probe was not reached. Check 1's detail starts with "sky", the sky that its plates are read under (state["sky"]:
    its name, weather, roll and width), also when not reached, so that the CHECK line shows it before its cut."""
    head = {"sky": state["sky"]} if probe == "sky" else {}
    if probe not in state["reached"]:
        return False, {**NOT_REACHED, **head}
    readings = state["readings"][probe]
    found = {plate: entry["reading"] for plate, entry in readings.items()}
    if probe == "sky":
        passed, detail = check_sky(found, state["expected"]["sky"])
        detail = {**head, **detail, "scale": state["scale"]}
    else:
        passed, detail = check_even(found)
    detail["settle"] = {plate: {key: entry[key] for key in ("captures", "settled", "means")}
                        for plate, entry in readings.items()}
    return passed, detail


def evaluate(state: dict) -> dict:
    """{n: (passed, detail)} of the four checks from the session's state; a check that was not reached fails with
    NOT_REACHED, and a check function that raises fails with the error's text."""
    def sky():
        return _plates_detail(state, "sky")

    def even():
        return _plates_detail(state, "even")

    def people():
        if "people" not in state["reached"]:
            return False, {**NOT_REACHED, "posed": len(state["posed"])}
        passed, detail = check_people(state["people"], state["posed"])
        return passed, {**detail, "workers": state["workers"]}

    def materials():
        if "materials" not in state["reached"]:
            return False, dict(NOT_REACHED)
        found = state["materials"]
        digests = {"with": found["with"]["digest"], "without": found["without"]["digest"],
                   "build": (state["build"] or {}).get("digest_sha256")}
        passed, detail = check_materials(found["with"]["enc"], found["without"]["enc"], digests)
        return passed, {**detail, "seconds": {name: found[name]["seconds"] for name in ("without", "with")}}

    checks = {}
    for n, function in ((1, sky), (2, even), (3, people), (4, materials)):
        try:
            checks[n] = function()
        except Exception as error:             # a check that cannot be evaluated is a FAIL with its reason
            checks[n] = (False, {"error": f"{type(error).__name__}: {error}"})
    return checks


def say_check(n: int, passed: bool, detail: dict) -> None:
    """Print "CHECK <n> PASS|FAIL <title>: <detail as JSON>", the detail cut to 2000 characters."""
    text = json.dumps(probe_look.json_safe(detail), default=str)
    isaac_app.say(f"CHECK {n} {'PASS' if passed else 'FAIL'} {TITLES[n]}: {text[:2000]}")


def build_report(plan: dict, state: dict, checks: dict, stopped, failure, timings: dict, versions: dict) -> dict:
    """report.json's record: the plan, the draw and the frame, the light ({"name": --light, "layer": the layer whose
    sky rule 1 read}), the checks with their titles and numbers, the rules and settings, the opens, the label product's
    readings (their number and whether each read "none" and False), the stop and the error, the inputs with the
    build's, the timings, the code hashes and the versions."""
    failed = [n for n, (passed, _) in checks.items() if not passed]
    log = state["log"]
    return {"format": FORMAT, "probe": "m5", "plan": {"name": plan["plan"], "sha256": plan["plan_sha256"]},
            "dataset": plan["dataset"], "draw": plan["draw"], "frame": plan["frame"]["key"],
            "frame_record": plan["frame"], "chosen": plan["chosen"],
            "light": {"name": plan["light"], "layer": plan["light_layer"]}, "pass": not failed,
            "checks": {str(n): {"title": TITLES[n], "pass": passed, **detail}
                       for n, (passed, detail) in checks.items()},
            "rules": dict(RULES),
            "settings": {"sky_tol": SKY_TOL, "even_tol": EVEN_TOL, "even_reading": EVEN_READING,
                         "worker_code": WORKER_CODE, "box_tol_m": box_tol_m(), "plates": list(PLATES),
                         "views": {"turns_deg": list(VIEW_TURNS_DEG), "distance_m": VIEW_DISTANCE_M,
                                   "rise_m": VIEW_RISE_M},
                         "settle": {"min": probe_look.SETTLE_MIN, "first": probe_look.DOME_SETTLE,
                                    "max": probe_look.SETTLE_MAX, "tol": probe_look.SETTLE_TOL},
                         "edge_px": probe_look.EDGE_PX, "settle_captures": render_frames.SETTLE_CAPTURES,
                         "rgb_product": plan["rgb"], "launch": isaac_app.launch_config(),
                         "exposure": isaac_app.FIXED_EXPOSURE},
            "opens": state["opens"], "label_readings": len(log),
            "label_readings_ok": all(reading.get(isaac_app.AA_ATTR) == isaac_app.AA_OFF
                                     and reading.get(isaac_app.AA_LIMITED_OPS) is False for reading in log),
            "stopped": stopped, "error": failure, "inputs": {**plan["inputs"], "build": state["build"]},
            "timings_s": timings, "code": plan["code"], "versions": versions}


def write_report(folder: str, report: dict) -> str:
    """Create folder/REPORT_NAME (paths.write_new of m5_paths.record_bytes of probe_look.json_safe(report), never
    overwritten) and return its path (absolute, forward slashes)."""
    path = paths.posix(os.path.join(folder, REPORT_NAME))
    paths.write_new(path, m5_paths.record_bytes(probe_look.json_safe(report)))
    return path


def run(app, plan: dict, began: float) -> None:
    """Everything after start(): session(), the checks (evaluate), their CHECK lines, report.json (build_report,
    write_report) and the end: PROBE PASS when every check passed; otherwise, raised after the record is written, the
    isaac_app.Refusal that stopped the session, any other error that stopped it (its type and text in the record's
    "error"; run_session then prints its traceback), or an isaac_app.Refusal naming the failed checks."""
    timings = {"start_s": isaac_app.seconds(began)}
    isaac_app.say(f"STARTED after {timings['start_s']} s")
    state = new_state()
    stopped, failure = None, None
    try:
        session(app, plan, state)
    except isaac_app.Refusal as refusal:
        stopped = refusal
    except Exception as error:                  # not a refusal: the record is written and the error passes on
        failure = error
    checks = evaluate(state)
    timings["total_s"] = isaac_app.seconds(began)
    for n, (passed, detail) in checks.items():
        say_check(n, passed, detail)
    failed = [str(n) for n, (passed, _) in checks.items() if not passed]
    report = build_report(plan, state, checks,
                          None if stopped is None else {"key": stopped.key, "reason": stopped.reason},
                          None if failure is None else {"type": type(failure).__name__, "text": str(failure)},
                          timings, render_frames.versions(plan["isaac"]))
    path = write_report(plan["folder"], report)
    isaac_app.say(f"wrote {paths.shown(path)}")
    if stopped is not None:
        raise stopped
    if failure is not None:
        raise failure
    if failed:
        raise isaac_app.Refusal(f"check{'s' if len(failed) > 1 else ''} {', '.join(failed)} failed; the checks are "
                                f"in {paths.shown(path)}")
    isaac_app.say("PROBE PASS")


def main(argv: list[str] | None = None) -> int:
    """The exit code. parse_args, then sys.argv is cut to the script's name (SimulationApp hands sys.argv to Kit),
    load_plan and the run folder (probe_look.make_run_folder) before start(), then run() in isaac_app.run_session,
    which finishes with exit code 0 when every check passed and 1 after a refusal, a failed check or a Python error.
    Under Kit's fast shutdown the session's finish() ends the process, so main returns only with a stand-in finish."""
    args = parse_args(argv)
    sys.argv = sys.argv[:1]
    plan = load_plan(args.plan, args.draw, args.frame, light=args.light)
    probe_look.make_run_folder(plan["folder"])
    sky = plan["sky"]
    isaac_app.say(f"probing draw {plan['draw']} ({plan['chosen']}), rule 1 on its {plan['light_layer']} layer (--light "
                  f"{plan['light']}), its sky {sky['name']} ({sky['weather']}, rolled by {sky['roll']} of "
                  f"{sky['width']} columns), and frame {plan['frame']['key']} of plan {plan['plan']}; the record goes "
                  f"to {paths.shown(plan['folder'])}/{REPORT_NAME}")
    began = time.perf_counter()
    return isaac_app.run_session(lambda app: run(app, plan, began), isaac_app.launch_config())


if __name__ == "__main__":
    sys.exit(main())
