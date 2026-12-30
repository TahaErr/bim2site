"""Isaac Sim smoke test (M0): two labelled boxes rendered through isaac_app and checked pixel by pixel.

    PYTHONIOENCODING=utf-8 D:/isaac/env/python.exe -B scripts/isaac/smoke_cube.py

It starts Isaac Sim with isaac_app.start() and creates a new stage with metersPerUnit 1 and upAxis Z. One app.update()
lets Kit finish opening the stage, which resets the render settings; then app.reset_render_settings() runs, and the
script stops unless /rtx/post/aa/op reads 0. The scene holds the centre box (1 m, centred at (10, 0, 0.5), class
"column", /World/CentreBox) and the side box (1 m, centred at (10, -8, 2.5), class "beam", /World/SideBox), each 12
triangles authored by scene_usd's own element function scene_usd._triangle_mesh (doubleSided, faceVarying normals,
the class label) with the material that scene_usd._preview_surface authors at scene_usd.CONCRETE's path under the
Scope /World/Looks, as in scene.usdc; a DistantLight; and camera.py's camera at {x 0, y 0, z 0.5, yaw 0, pitch 0,
roll 0}, which looks along +x. isaac_app.attach_annotators makes the render product and turns its post anti-aliasing
off: the op "none" and limitedOps false (while limitedOps is true, RTX does not honour "none"; isaac_app's docstring
gives the probe evidence). After three warm-up captures, one capture is checked. Immediately before it, and before
each capture of check 7, isaac_app.require_render_settings reads the render settings and stops the run unless the
render product reads both values.
1. the "column" pixels are exactly rows 489-590 by columns 909-1010, MASK_PIXELS = 10,404 pixels (pixel centres at
   i + 0.5; corner sampling would give 103 columns);
2. the depth of every "column" pixel is 9.5 m within 1 mm (distance to the image plane);
3. pixel (row 330, column 1800) is "beam" with depth 9.5 m within 1 mm (its Euclidean range would be 12.70 m), and
   every "beam" pixel has row < 540 and column > 1600 (rows top-down, no mirror);
4. the instance ids at (540, 960) and (330, 1800) differ and map to /World/CentreBox and /World/SideBox;
5. pixel (100, 100) is background: semantic BACKGROUND or UNLABELLED, depth 0 or inf;
6. Kit's cache or data folder (its tokens ${cache} and ${data}) lies in the portable root D:/isaac/kit and exists after
   the captures; the sizes of D:/isaac/kit, of the C: places AppData/Local/ov and .nvidia-omniverse and of the pip
   install's kit folder, taken before start() and after the last capture, are reported, each with the number of
   folders and files that its size walk could not read (expected 0);
7. tie resolution, in two steps of two captures each. The tie: the two-triangle quad /World/CentreQuad ("slab") is
   authored flush with the centre box's front face, and then the centre box is authored again with
   inset.inset_vertices(points, normals, 0.0001) as its points (float32, half the tier step); both captures must give
   equal class codes, with all MASK_PIXELS pixels of check 1 "slab" and no pixel of the frame "column". The control:
   the quad is authored again at inset.inset_vertices of its own points and normals with 0.0001 (float32), which puts
   it 0.1 mm into the box, behind the box's front face, and then the centre box at its original points; both captures
   must give equal class codes, with all MASK_PIXELS pixels "column" and no pixel of the frame "slab". Both steps
   write the quad first and the centre box last, and the quad is the later prim of the stage in both. Check 7 passes
   only when both hold, so its result follows the 0.1 mm offset and not the order in which the prims were authored.
   Every mesh is authored through scene_usd._triangle_mesh with the same material. Before a mesh that exists is
   authored again (author_again), its normals are cleared, because USD records no change when a value is set to the
   value it already has; after the clear, setting them is a change. Kit's warning stays all the same: fix round 2's
   probe run 3 (the smoke flow with Kit-log markers) logged "Mesh '/World/CentreBox' update topology/point without
   updating normal, fallback to smooth normal" at the first tie capture, after the tie had cleared the box's normals.
   Kit logs that warning at most once per process (two later moves without a clear logged nothing), so the silence
   of the control shows nothing. Labels and depth do not use normals, and no rgb is kept after check 7;
8. anti-aliasing off: in the checked capture's rgb, every pixel of the one-pixel ring just outside the check 1 mask
   (rows 488 and 591 over columns 908 to 1011, columns 908 and 1011 over rows 488 to 591; RING_PIXELS = 412 pixels)
   has exactly the rgb of pixel (100, 100), the background.
Each check prints PASS or FAIL. The script then writes work/out/isaac/m0/smoke/: rgb.png, sem.png
(encode.encode_semantic) and depth.png (encode.encode_depth) of the checked capture, and report.json last (checks,
timings, settings, and the raw idToLabels maps and background depth that the annotators returned). Its settings are
the launch config, the carb values after reset_render_settings() ("after_reset"), the reading of
require_render_settings before the checked capture ("before_capture") and the reading of isaac_app.render_settings
at the end ("at_end"), with the carb values as read. It prints SMOKE PASS when every check passes and exits 1
otherwise; when require_render_settings refuses, the run stops with its message and exit 1, and nothing is written.

It stops before start() with the rename instruction when the output folder exists, and every file is created new.
Before start() it imports only numpy, paths and isaac_app; pxr, omni, carb, isaacsim and the modules that import labels
(inset, encode, scene_usd) are imported after start(), because importing labels puts scripts/cmp728 first on sys.path.
The pass and fail logic of checks 1 to 5, 7 and 8 lives in functions that take captures or class codes and need no
Isaac (check_scene, tie_verdict, control_verdict, check_ring), so the project environment tests it on synthetic
captures. The size walk of check 6 only stats files: its places belong to Kit, hold no project data and lie outside
the places of paths.check_allowed, so they are not passed through it.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

import numpy as np

import isaac_app
import paths

OUT = os.path.join(paths.OUT_DIR, "m0", "smoke")
RENAME = "rename {folder} to {name}.<YYYYmmdd-HHMM> first"
POSE = {"x": 0.0, "y": 0.0, "z": 0.5, "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0}
WORLD_PATH, CAMERA_PATH, LIGHT_PATH = "/World", "/World/Cam", "/World/Light"
CENTRE_BOX = ("/World/CentreBox", (10.0, 0.0, 0.5), "column")      # prim path, centre, class
SIDE_BOX = ("/World/SideBox", (10.0, -8.0, 2.5), "beam")
QUAD = ("/World/CentreQuad", "slab")
BOX_SIZE_M = 1.0
ROWS, COLS = slice(489, 591), slice(909, 1011)                   # check 1: rows 489-590 by columns 909-1010
MASK_PIXELS = 10404
RING_ROWS, RING_COLS = slice(488, 592), slice(908, 1012)         # check 8: the mask and the one-pixel ring around it
RING_PIXELS = 412                                                # 104 x 104 - 102 x 102
DEPTH_M, DEPTH_TOL_M = 9.5, 0.001
CENTRE_PIXEL, BEAM_PIXEL, BACKGROUND_PIXEL = (540, 960), (330, 1800), (100, 100)     # (row, column)
TIE_INSET_M = 0.0001
WARM_UP_CAPTURES = 3
HOME = os.path.expanduser("~")
PLACES = (paths.KIT_ROOT, os.path.join(HOME, "AppData", "Local", "ov"), os.path.join(HOME, ".nvidia-omniverse"),
          os.path.join(sys.prefix, "Lib", "site-packages", "isaacsim", "kit"))     # check 6, the last: pip's kit
TITLES = {1: "centre box mask", 2: "centre box depth", 3: "beam pixel and orientation", 4: "instance ids",
          5: "background pixel", 6: "portable root", 7: "tie resolution", 8: "anti-aliasing off"}


def box_triangles(centre, size: float) -> tuple[np.ndarray, np.ndarray]:
    """(points, normals), each (36, 3) float64: an axis-aligned cube with the edge size centred at centre, as 12
    triangles (two per face) wound counter-clockwise seen from outside, each vertex carrying its face's outward
    normal."""
    c, half = np.asarray(centre, dtype=np.float64), size / 2.0
    points, normals = [], []
    for axis in range(3):
        u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
        for sign in (-1.0, 1.0):
            n = sign * np.eye(3)[axis]
            quad = [c + half * (n + a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            if np.dot(np.cross(quad[1] - quad[0], quad[2] - quad[0]), n) < 0:
                quad.reverse()
            for i in (0, 1, 2, 0, 2, 3):
                points.append(quad[i])
                normals.append(n)
    return np.array(points), np.array(normals)


def classes(cap: dict) -> tuple:
    """(the class codes of the capture's semantic ids by encode.encode_semantic, None), or (None, the text of its
    refusal) when it refuses the semantic map."""
    import encode
    try:
        return encode.encode_semantic(*cap["sem"]), None
    except ValueError as refusal:
        return None, str(refusal)


def entry(id_to_labels: dict, i: int):
    """The idToLabels entry of id i, whose key may be an int or its string."""
    return id_to_labels.get(i, id_to_labels.get(str(i)))


def class_name(code: int) -> str:
    import labels
    return "sky" if code == labels.SKY else labels.CLASSES[code] if code < len(labels.CLASSES) else str(code)


def extent(mask: np.ndarray) -> dict:
    """{"rows": [first, last], "columns": [first, last]} of the mask's pixels; None for both when it has none."""
    rows, cols = np.nonzero(mask)
    if not rows.size:
        return {"rows": None, "columns": None}
    return {"rows": [int(rows.min()), int(rows.max())], "columns": [int(cols.min()), int(cols.max())]}


def number(x) -> float | str:
    """x as a float when finite, else Python's repr of it ('inf', 'nan'), so that report.json stays strict JSON."""
    x = float(x)
    return x if math.isfinite(x) else repr(x)


def check_scene(cap: dict, codes, refusal) -> dict:
    """Checks 1 to 5 on the checked capture: {n: (passed, detail)}. codes are classes(cap)'s class codes; when
    encode_semantic refused the map (refusal), checks 1 to 3 fail with its text. Check 1 needs the "column" pixels to
    be exactly ROWS by COLS and to number MASK_PIXELS."""
    import encode
    import labels
    out = {}
    depth = cap["depth"]
    if codes is None:
        out.update({n: (False, {"encode_semantic": refusal}) for n in (1, 2, 3)})
    else:
        column = codes == labels.CODE["column"]
        expected = np.zeros(column.shape, dtype=bool)
        expected[ROWS, COLS] = True
        out[1] = (bool(np.array_equal(column, expected)) and int(column.sum()) == MASK_PIXELS,
                  {"pixels": int(column.sum()), **extent(column)})
        d = depth[column].astype(np.float64)
        out[2] = (bool(d.size > 0 and np.all(np.abs(d - DEPTH_M) <= DEPTH_TOL_M)),
                  {"pixels": int(d.size), "min_m": number(d.min()) if d.size else None,
                   "max_m": number(d.max()) if d.size else None})
        beam = codes == labels.CODE["beam"]
        at = float(depth[BEAM_PIXEL])
        box = extent(beam)
        out[3] = (bool(beam[BEAM_PIXEL]) and abs(at - DEPTH_M) <= DEPTH_TOL_M and box["rows"] is not None
                  and box["rows"][1] < 540 and box["columns"][0] > 1600,
                  {"class": class_name(int(codes[BEAM_PIXEL])), "depth_m": number(at), "pixels": int(beam.sum()),
                   **box})
    ids, id_to_labels = cap["inst"]
    found = [int(ids[CENTRE_PIXEL]), int(ids[BEAM_PIXEL])]
    prims = [entry(id_to_labels, i) for i in found]
    out[4] = (found[0] != found[1] and prims == [CENTRE_BOX[0], SIDE_BOX[0]], {"ids": found, "prims": prims})
    sem_ids, sem_map = cap["sem"]
    background = entry(sem_map, int(sem_ids[BACKGROUND_PIXEL]))
    name = background.get("class") if isinstance(background, dict) else background
    at = float(depth[BACKGROUND_PIXEL])
    out[5] = (name in encode.NO_LABEL and (at == 0.0 or at == math.inf), {"semantic": background, "depth": number(at)})
    return out


def _order_verdict(first: np.ndarray, last: np.ndarray, winner: str, loser: str, separation: float) -> tuple:
    """(passed, detail) from the class codes of two captures: they are equal, all MASK_PIXELS pixels of the check 1
    mask are winner and no pixel of the frame is loser. detail: {"equal", "<winner>_pixels" (counted over the mask),
    "<loser>_pixels" (counted over the frame), "separation_m": separation}."""
    import labels
    won = int((last[ROWS, COLS] == labels.CODE[winner]).sum())
    lost = int((last == labels.CODE[loser]).sum())
    equal = bool(np.array_equal(first, last))
    return (equal and won == MASK_PIXELS and lost == 0,
            {"equal": equal, f"{winner}_pixels": won, f"{loser}_pixels": lost, "separation_m": separation})


def tie_verdict(first: np.ndarray, last: np.ndarray, separation: float) -> tuple:
    """Check 7's tie outcome from the class codes of its two captures: equal, all MASK_PIXELS pixels of the check 1
    mask "slab" and no pixel of the frame "column"."""
    return _order_verdict(first, last, "slab", "column", separation)


def control_verdict(first: np.ndarray, last: np.ndarray, separation: float) -> tuple:
    """Check 7's control outcome from the class codes of its two captures: equal, all MASK_PIXELS pixels of the check 1
    mask "column" and no pixel of the frame "slab"."""
    return _order_verdict(first, last, "column", "slab", separation)


def ring_mask(shape: tuple) -> np.ndarray:
    """The one-pixel ring just outside the check 1 mask as a bool array of shape (H, W): rows 488 and 591 over columns
    908 to 1011 and columns 908 and 1011 over rows 488 to 591, RING_PIXELS pixels in a 1080 x 1920 image."""
    ring = np.zeros(shape, dtype=bool)
    ring[RING_ROWS, RING_COLS] = True
    ring[ROWS, COLS] = False
    return ring


def check_ring(rgba) -> tuple:
    """Check 8, (passed, detail): the ring of ring_mask holds RING_PIXELS pixels, and each has exactly the rgb of
    BACKGROUND_PIXEL, so no edge of the centre box was blended into the background. The detail holds the ring's pixel
    count, the number of ring pixels whose rgb differs from the background's, the number of distinct ring rgb values
    and the background rgb."""
    rgb = np.asarray(rgba)[..., :3]
    ring = rgb[ring_mask(rgb.shape[:2])]
    background = rgb[BACKGROUND_PIXEL]
    differ = int(np.any(ring != background, axis=1).sum())
    return (len(ring) == RING_PIXELS and differ == 0,
            {"ring_pixels": int(len(ring)), "differ": differ, "distinct_values": int(len(np.unique(ring, axis=0))),
             "background_rgb": background.tolist()})


def author_again(stage, path: str, points, normals, material, label: str) -> None:
    """Author the existing mesh at path again through scene_usd._triangle_mesh, after clearing its authored normals.
    USD records no change when a value is set to the value it already has, so without the clear the normals, equal to
    those already authored, would not be a change; after the clear, setting them is one (two notices for normals).
    Hydra still warned once for the centre box at check 7's first tie capture (see the module docstring, item 7)."""
    from pxr import UsdGeom
    import scene_usd
    UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetNormalsAttr().Clear()
    scene_usd._triangle_mesh(stage, path, points, normals, material, label)


def author_tie(stage, material, points: np.ndarray, normals: np.ndarray) -> float:
    """Check 7's tie scene: the quad QUAD, the centre box's two front-face triangles (x = 9.5, normal -x), as a new mesh
    through scene_usd._triangle_mesh, and the centre box again (author_again) at inset.inset_vertices(points, normals,
    TIE_INSET_M), both with material. points and normals are the centre box's as box_triangles gave them. Returns the
    separation in metres: the box's front face (float32, as authored) minus the quad's x."""
    import inset
    import scene_usd
    front = np.all(normals == (-1.0, 0.0, 0.0), axis=1)
    scene_usd._triangle_mesh(stage, QUAD[0], points[front], normals[front], material, QUAD[1])
    moved = inset.inset_vertices(points, normals, TIE_INSET_M)
    author_again(stage, CENTRE_BOX[0], moved, normals, material, CENTRE_BOX[2])
    return float(np.float32(moved[front][0, 0])) - float(points[front][0, 0])


def author_control(stage, material, points: np.ndarray, normals: np.ndarray) -> float:
    """Check 7's control scene, after author_tie and in author_tie's order (the quad first, the centre box last): the
    quad again at inset.inset_vertices of its own points and normals with TIE_INSET_M, which moves it 0.1 mm into the
    box, behind the box's front face, and then the centre box again at points; both through author_again with
    material. Returns the separation in metres: the quad's x (float32, as authored) minus the box's front face."""
    import inset
    front = np.all(normals == (-1.0, 0.0, 0.0), axis=1)
    quad = inset.inset_vertices(points[front], normals[front], TIE_INSET_M)
    author_again(stage, QUAD[0], quad, normals[front], material, QUAD[1])
    author_again(stage, CENTRE_BOX[0], points, normals, material, CENTRE_BOX[2])
    return float(np.float32(quad[0, 0])) - float(points[front][0, 0])


def check_tie(stage, render_product, annotators: dict, material, points: np.ndarray, normals: np.ndarray,
              timings: dict) -> tuple:
    """Check 7, ((passed, detail), the last capture). The tie (author_tie) and then the control (author_control) are
    captured twice each, every capture immediately after isaac_app.require_render_settings(render_product); the tie
    must pass tie_verdict and the control control_verdict. detail is {"tie": ..., "control": ...}, each with "pass",
    "equal", the slab and column pixel counts (the class that must win counted over the check 1 mask, the class that
    must lose counted over the whole frame) and "separation_m", or with the refusals of encode_semantic. points and
    normals are the centre box's as box_triangles gave them. The meshes that exist are authored again by author_again,
    normals cleared first; Kit still logs its smooth-normal fallback for the centre box once, at the first tie capture
    (module docstring, item 7)."""
    outcomes, last = {}, None
    for name, author, verdict in (("tie", author_tie, tie_verdict), ("control", author_control, control_verdict)):
        separation = author(stage, material, points, normals)
        caps, timings[name + "_captures_s"] = [], []
        for _ in range(2):
            isaac_app.require_render_settings(render_product)
            began = time.perf_counter()
            caps.append(isaac_app.capture(annotators))
            timings[name + "_captures_s"].append(isaac_app.seconds(began))
        (first, refused_first), (codes, refused_last) = classes(caps[0]), classes(caps[1])
        if first is None or codes is None:
            outcomes[name] = (False, {"encode_semantic": [refused_first, refused_last]})
        else:
            outcomes[name] = verdict(first, codes, separation)
        last = caps[1]
    return ((all(ok for ok, _ in outcomes.values()),
             {name: {"pass": ok, **detail} for name, (ok, detail) in outcomes.items()}), last)


def folder_size(path: str) -> tuple:
    """(bytes, skipped): the total size of the files under path from os.lstat (no file is opened), and the number of
    folders that os.walk could not list plus the files whose lstat failed, each of which leaves the size low; (None, 0)
    when path is not a folder."""
    if not os.path.isdir(path):
        return None, 0
    errors = []
    total = 0
    for root, _, files in os.walk(path, onerror=errors.append):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError as error:                     # removed while Kit runs, or not readable
                errors.append(error)
    return total, len(errors)


def place_sizes() -> dict:
    """{"sizes": {place: bytes}, "skipped": {place: count}} of PLACES by folder_size, places with forward slashes."""
    out = {"sizes": {}, "skipped": {}}
    for place in PLACES:
        name = place.replace("\\", "/")
        out["sizes"][name], out["skipped"][name] = folder_size(place)
    return out


def check_places(before: dict) -> tuple:
    """Check 6, (passed, detail): Kit's ${cache} or ${data} folder lies in paths.KIT_ROOT and exists; the detail holds
    Kit's cache, data and logs folders, and the sizes of PLACES and the counts that their size walks skipped, before
    start() (before, from place_sizes) and now."""
    import carb.tokens
    tokens = carb.tokens.get_tokens_interface()
    folders = {name: os.path.abspath(tokens.resolve("${" + name + "}")) for name in ("cache", "data", "logs")}
    root = os.path.normcase(os.path.abspath(paths.KIT_ROOT))
    held = [name for name in ("cache", "data") if os.path.isdir(folders[name])
            and os.path.normcase(folders[name]).startswith(root + os.sep)]
    after = place_sizes()
    return (bool(held), {"kit_folders": {name: path.replace("\\", "/") for name, path in folders.items()},
                         "in_portable_root": held, "sizes_before": before["sizes"], "sizes_after": after["sizes"],
                         "skipped_before": before["skipped"], "skipped_after": after["skipped"]})


def annotator_record(cap: dict) -> dict:
    """The raw output that Task 6's encoders rely on: the idToLabels maps of the semantic and the instance annotator
    (keys as strings, as JSON has them), the type names of their keys, and repr of the depth at BACKGROUND_PIXEL."""
    record = {}
    for role, name in (("sem", "semantic"), ("inst", "instance")):
        id_to_labels = cap[role][1]
        record[name + "_idToLabels"] = {str(key): value for key, value in id_to_labels.items()}
        record[name + "_key_types"] = sorted({type(key).__name__ for key in id_to_labels})
    record["depth_100_100"] = repr(float(cap["depth"][BACKGROUND_PIXEL]))
    return record


def json_default(value):
    return value.item() if isinstance(value, np.generic) else repr(value)


def say_check(n: int, passed: bool, detail: dict) -> None:
    isaac_app.say(f"CHECK {n} {'PASS' if passed else 'FAIL'} {TITLES[n]}: {json.dumps(detail, default=json_default)}")


def run(app, timings: dict, places_before: dict, began: float) -> bool:
    """Everything after start(): the scene, the captures, the checks and the outputs. True when every check passes;
    False, with nothing rendered or written, when /rtx/post/aa/op does not read 0 after reset_render_settings().
    isaac_app.require_render_settings raises RuntimeError, before anything is written, when the render product's post
    anti-aliasing is not off at a capture that is checked."""
    from pxr import Gf, UsdGeom, UsdLux
    import isaacsim.core.experimental.utils.stage as stage_utils
    import encode
    import scene_usd

    step = time.perf_counter()
    stage = stage_utils.create_new_stage()               # held for the whole run
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    app.update()                                         # Kit finishes opening the stage
    app.reset_render_settings()
    settings = {"launch": isaac_app.launch_config(), "after_reset": isaac_app.effective_render_settings()}
    isaac_app.say(f"render settings after reset_render_settings(): {settings['after_reset']}")
    if settings["after_reset"]["/rtx/post/aa/op"] != 0:
        isaac_app.say(f"STOP: /rtx/post/aa/op reads {settings['after_reset']['/rtx/post/aa/op']!r} after "
                      "reset_render_settings(), not 0; nothing was rendered")
        isaac_app.say("SMOKE FAIL")
        return False
    UsdGeom.Xform.Define(stage, WORLD_PATH)
    UsdGeom.Scope.Define(stage, scene_usd.LOOKS_PATH)    # the materials' Scope, as in scene.usdc
    material = scene_usd._preview_surface(stage, *scene_usd.CONCRETE)
    points, normals = box_triangles(CENTRE_BOX[1], BOX_SIZE_M)
    scene_usd._triangle_mesh(stage, CENTRE_BOX[0], points, normals, material, CENTRE_BOX[2])
    scene_usd._triangle_mesh(stage, SIDE_BOX[0], *box_triangles(SIDE_BOX[1], BOX_SIZE_M), material, SIDE_BOX[2])
    light = UsdLux.DistantLight.Define(stage, LIGHT_PATH)
    light.CreateIntensityAttr(3000.0)
    # the light travels along its -z, turned to (0.71, 0, -0.71): from behind the camera and above, onto the front faces
    UsdGeom.Xformable(light.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(0.0, -45.0, 0.0))
    cam = isaac_app.make_camera(stage, CAMERA_PATH)
    isaac_app.set_camera_pose(cam.GetPrim(), POSE)
    render_product, annotators = isaac_app.attach_annotators(CAMERA_PATH, (1920, 1080))
    timings["scene_s"] = isaac_app.seconds(step)
    timings["warm_up_s"] = []
    for _ in range(WARM_UP_CAPTURES):
        step = time.perf_counter()
        isaac_app.capture(annotators)
        timings["warm_up_s"].append(isaac_app.seconds(step))
    settings["before_capture"] = isaac_app.require_render_settings(render_product)
    isaac_app.say("render settings before the checked capture: "
                  f"{json.dumps(settings['before_capture'], default=json_default)}")
    step = time.perf_counter()
    cap = isaac_app.capture(annotators)
    timings["capture_s"] = isaac_app.seconds(step)
    codes, refusal = classes(cap)
    checks = check_scene(cap, codes, refusal)
    checks[8] = check_ring(cap["rgba"])
    for n in range(1, 6):
        say_check(n, *checks[n])
    checks[7], final = check_tie(stage, render_product, annotators, material, points, normals, timings)
    checks[6] = check_places(places_before)
    for n in (6, 7, 8):
        say_check(n, *checks[n])
    settings["at_end"] = isaac_app.render_settings(render_product)
    timings["total_s"] = isaac_app.seconds(began)
    record = {"checked_capture": annotator_record(cap), "final_capture": annotator_record(final)}
    isaac_app.say(f"ANNOTATORS {json.dumps(record, default=json_default)}")
    isaac_app.say(f"SETTINGS {json.dumps(settings, default=json_default)}")
    isaac_app.say(f"TIMINGS {json.dumps(timings)}")
    passed = all(ok for ok, _ in checks.values())
    files = {"rgb.png": encode.png_bytes(encode.rgb_of(cap["rgba"]))}
    if codes is not None:
        files["sem.png"] = encode.png_bytes(codes)
    files["depth.png"] = encode.png_bytes(encode.encode_depth(cap["depth"]))
    report = {"pass": passed,
              "checks": {str(n): {"title": TITLES[n], "pass": checks[n][0], **checks[n][1]} for n in sorted(checks)},
              "timings_s": timings, "settings": settings, "instance_annotator": isaac_app.INSTANCE_ANNOTATOR,
              "annotators": record, "files": sorted(files)}
    os.makedirs(OUT)
    for name, data in files.items():
        paths.write_new(os.path.join(OUT, name), data)
    paths.write_new(os.path.join(OUT, "report.json"),
                    (json.dumps(report, indent=1, default=json_default) + "\n").encode("utf-8"))
    isaac_app.say(f"wrote {paths.shown(OUT)}: {', '.join(sorted(files))}, report.json")
    isaac_app.say("SMOKE PASS" if passed else "SMOKE FAIL")
    return passed


def main() -> None:
    """Stop with the rename instruction when OUT exists; else start Isaac Sim, run() and finish() with exit status 0
    when every check passes and 1 otherwise (a Python exception prints its traceback first)."""
    if os.path.lexists(OUT):
        raise SystemExit(RENAME.format(folder=paths.shown(OUT), name=os.path.basename(OUT)))
    places_before = place_sizes()
    began = time.perf_counter()
    app = isaac_app.start()
    timings = {"start_s": isaac_app.seconds(began)}
    isaac_app.say(f"STARTED after {timings['start_s']} s")
    passed = False
    try:
        passed = run(app, timings, places_before, began)
    except Exception:
        traceback.print_exc()
    finally:
        isaac_app.finish(app, exit_code=0 if passed else 1)


if __name__ == "__main__":
    main()
