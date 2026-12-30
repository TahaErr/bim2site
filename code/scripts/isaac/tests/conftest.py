"""Shared helpers and markers of the scripts/isaac tests (project environment only).

Test files import them with `from conftest import ...`. The helpers write small scene packages in the format of
scripts/cmp728/sim3d/CONTRACT.md: a scene.json and a geometry.bin of non-indexed triangles, 8 float32 per vertex;
write_draw_package writes the synthetic scene of the draw stages. make_dataset and meta write browser datasets and their
frame records (meta.json) in the format of the same contract, and draw_record gives a frame record of M2's frames.json.
write_texture_sets writes a small texture bake in the format of Task 10's textures.json. run_node runs a Node script of
scripts/isaac/node on a JSON request and returns its JSON response. An autouse fixture puts TMP, TEMP and
tempfile.tempdir back after every test. clutter_scene, scene_json and clutter_cases give the synthetic scenes and cases
of clutter.py's tests and of its node oracle clutter_ref.mjs. loaded_on_import lists the modules that a fresh Python
loads with a given module.
"""
from __future__ import annotations

import ast
import copy
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
from typing import NamedTuple

import numpy as np
import pytest

ISAAC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ISAAC_DIR not in sys.path:
    sys.path.insert(0, ISAAC_DIR)                 # paths.py then adds the CMP 728 folders

import camera as C  # noqa: E402
import paths as P  # noqa: E402

LAYOUT = "interleaved float32: position x y z, normal x y z, uv u v (32 bytes per vertex)"
IFC_OF_ROLE = {"column": "IfcColumn", "wall": "IfcWall", "beam": "IfcBeam", "slab": "IfcSlab",
               "stair": "IfcStairFlight", "other": "IfcBuildingElementProxy"}
COL_OBB = {"cx": 1.0, "cy": 1.0, "ux": 1.0, "uy": 0.0, "a": 0.25, "b": 0.15}
NODE_DIR = os.path.join(ISAAC_DIR, "node")
NODE_VERSION = "v24.19.0"                       # the node release whose V8 the ports equal (M2 minor 96)
STAGES_SHA256_PREFIX = "acb7abf9b07f591e"       # the start of the frozen stages.js's sha256 (M2 minor 96)
NODE_MAX_BYTES = 20_000_000                    # an M3 Node test's request and response files, together
# the start of each frozen file's sha256 that an M3 Node oracle names (Global Constraints)
FROZEN_PREFIXES = {"stages_sha256": "acb7abf9b07f591e", "clutter_sha256": "8158cd48cc0b3919",
                   "datagen_run_sha256": "f8a2b2281507f800", "datagen_math_sha256": "af0292a7876b96f7",
                   "app_sha256": "2d99d6a7ef86e832"}
# the start of each frozen browser file's sha256 that an M4 Node oracle names (M4 Task 1): vehicles.js, lidar.js and
# sensors.js of scripts/cmp728/sim3d/web and the vendored three.module.js that sensors.js imports
M4_FROZEN_PREFIXES = {"vehicles_sha256": "f2af8383f4c0b01c", "lidar_sha256": "404cc6c89494eb47",
                      "sensors_sha256": "6674f7a2f4abc5e0", "three_sha256": "ce1fa418de16a194"}
# the start of the sha256 of the frozen Python modules that M4 loads through frozen.load (scripts/cmp728)
FROZEN_PY_PREFIXES = {"robot_sha256": "624ff774d1f4a732", "tours_sha256": "1291308fdcaebe6b"}

NEEDS_SCENE = pytest.mark.skipif(not os.path.isdir(os.path.join(P.SCENES_DIR, P.SCENE_ID)), reason="base scene missing")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node missing")

IMAGES = ("rgb.jpg", "sem.png", "inst.png", "depth.png")
POSE = {"x": 30.0, "y": 20.0, "z": 6.4, "h": 1.5, "yaw_deg": 10.0, "pitch_deg": 5.0, "roll_deg": 0.0}
SLAB_CAST = ("concrete", "stripping", "formwork_cast")      # the storey states that cast the slab above (CONTRACT.md)
DRAW_SEEDS = {"geometry": 20261129, "plywood": 1, "clutter": 2}
FRAMES_PER_DRAW = 5                                         # frames per scene draw of the page (DATAGEN_DESIGN.md)
# the fields of meta()'s instance records by kind: a concrete column, a clutter item and a page prop
INSTANCE_FIELDS = {"element": {"role": "column", "state": "concrete", "open_faces": []},
                   "clutter": {"role": None, "state": None, "open_faces": None, "clutter_kind": "debris",
                               "subkind": None, "obb": {"cx": 0.0, "cy": 0.0, "ux": 1.0, "uy": 0.0, "a": 0.5, "b": 0.4},
                               "box": [0, 0, 8, 8]},
                   "prop": {"role": "prop", "state": "prop", "open_faces": None}}
# write_draw_package's slab footprints (counter-clockwise) and the hole of its storey-1 slab (clockwise)
DRAW_FLOOR = ((0.0, 0.0), (4.8, 0.0), (4.8, 3.6), (0.0, 3.6))
DRAW_CEILING = ((0.0, 0.0), (2.4, 0.0), (2.4, 2.4), (0.0, 2.4))
DRAW_HOLE = ((1.6, 1.6), (1.6, 2.0), (2.0, 2.0), (2.0, 1.6))
# Task 10's texture sets in the order of its textures.json, with their tiles (m), whole tiles as JSON integers as the
# bake writes them, and the colour space of each map
TEXTURE_TILES = {"concrete": 2.4, "beam": 2.4, "slab": 4, "film": 2.5, "raw": 2.5, "timber": 1, "steel": 0.5,
                 "rebar": 0.2, "soil": 6}
TEXTURE_SPACES = {"map": "sRGB", "rough": "raw", "normal": "raw"}


def _js_integer(text: str):
    """A JSON integer as node wrote it. Every JavaScript number is a double, and node writes one below 1e21 in plain
    digits, so an integer past 2 ** 53 is read as that double (float), not as Python's exact int of the digits."""
    value = int(text)
    return value if abs(value) <= 2 ** 53 else float(text)


# the strings that the oracles write for the numbers JSON cannot hold (stages_ref.mjs), read back as those doubles
SPECIAL_NUMBERS = {"-0": -0.0, "NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def _special_numbers(value):
    """value with every string of SPECIAL_NUMBERS among its values (not its keys), at any depth, read as its double."""
    if isinstance(value, str):
        return SPECIAL_NUMBERS.get(value, value)
    if isinstance(value, list):
        return [_special_numbers(v) for v in value]
    if isinstance(value, dict):
        return {k: _special_numbers(v) for k, v in value.items()}
    return value


def run_node(script, request, tmp_path) -> dict:
    """The parsed JSON response of `node scripts/isaac/node/<script> <request> <response>`. request is written as
    compact JSON (NaN refused) to a new file in tmp_path, and the response path is a file there that does not exist
    yet; both pass paths.check_writable. node runs with check=True, timeout=600 and its output captured; when it
    fails, its stderr is added to the CalledProcessError as a note. Numbers are read as node's doubles
    (_js_integer), and the strings "-0", "NaN", "Infinity" and "-Infinity" as -0.0, NaN and the infinities (M2 minor
    94)."""
    i = 0
    while any(os.path.exists(os.path.join(tmp_path, f"{kind}-{i}.json")) for kind in ("request", "response")):
        i += 1
    request_path = P.check_writable(os.path.join(tmp_path, f"request-{i}.json"))
    response_path = P.check_writable(os.path.join(tmp_path, f"response-{i}.json"))
    with open(request_path, "x", encoding="utf-8") as f:
        json.dump(request, f, allow_nan=False, separators=(",", ":"))
    try:
        subprocess.run(["node", os.path.join(NODE_DIR, script), request_path, response_path], check=True,
                       timeout=600, capture_output=True)
    except subprocess.CalledProcessError as e:
        e.add_note(e.stderr.decode("utf-8", "replace"))
        raise
    with open(response_path, encoding="utf-8") as f:
        text = f.read()
    response = json.loads(text, parse_int=_js_integer)
    return _special_numbers(response) if any(f'"{s}"' in text for s in SPECIAL_NUMBERS) else response


def node_bytes(tmp_path) -> int:
    """The bytes of the request and response files that run_node wrote in tmp_path, together (an M3 Node test
    asserts that they stay below NODE_MAX_BYTES)."""
    return sum(os.path.getsize(os.path.join(tmp_path, name)) for name in os.listdir(tmp_path)
               if name.startswith(("request-", "response-")) and name.endswith(".json"))


def needs_dataset(name):
    """Skip the test when the dataset folder DATASETS_DIR/name is missing."""
    return pytest.mark.skipif(not os.path.isdir(os.path.join(P.DATASETS_DIR, name)), reason=f"dataset {name} missing")


def needs_stage(path):
    """Skip the test when the M3 stage file path (a draw stage that M4's tour runs open) is missing (M4 Task 1)."""
    return pytest.mark.skipif(not os.path.isfile(path), reason=f"M3 stage {path} missing")


def make_dataset(folder, config, frames):
    """Write config.json into folder (made when missing) and, per "cNNN/fNNNN" of frames, the folder
    frames/cNNN/fNNNN with the four image files (empty) and a meta.json: a dict is written as JSON, a str as it is,
    None writes no meta.json. Returns the folder as a string."""
    folder = str(folder)
    os.makedirs(os.path.join(folder, "frames"), exist_ok=True)
    with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)
    for rel, content in frames.items():
        frame_dir = os.path.join(folder, "frames", *rel.split("/"))
        os.makedirs(frame_dir)
        for name in IMAGES:
            with open(os.path.join(frame_dir, name), "wb"):
                pass
        if content is not None:
            with open(os.path.join(frame_dir, "meta.json"), "w", encoding="utf-8") as f:
                f.write(content if isinstance(content, str) else json.dumps(content))
    return folder


def meta_sha(name):
    """The sha256 of make_dataset's image file `name`; every one of them is empty."""
    return hashlib.sha256(b"").hexdigest()


def meta(states, clutter=(), mode="target", fx=976.9, elements=(5000, 700), props=(), mixed=(), names=None,
         seeds=None, combo=0, frame=0, draw=None, exposure=0.9):
    """A base-frame meta.json as datagen_run.js frameMeta writes it, with the fields that the scripts read: scene
    SCENE_ID, the numbers combo, frame and draw (by default frame // FRAMES_PER_DRAW, the page's draw), mode, the camera
    POSE with camera.INTRINSICS (fx replaced) and exposure, one storey record per state (a base frame has six),
    scene_draw, the instances, and files with the sha256 of make_dataset's empty image files.

    A storey record is {index, name, state, slab_above, floor, mixed}: names[k] (by default "name of storey k"); the
    state as given; slab_above and floor by the browser's rules on the states as given, none emptied (the slab above a
    storey in SLAB_CAST is cast, and storey 0 and a storey on a cast slab have a floor); and mixed[k], storey k's front
    settings (None past the end of mixed). scene_draw is {seeds (DRAW_SEEDS, or seeds), sun_elevation, sun_azimuth,
    clutter_density, requested (the states), mixed (the storey records' settings)}. The instances are one per pixel
    count of kind "element", "clutter" and "prop", with the ids 0, 1, ... in that order: each has group = id, stands
    on storey 0 with its state as storey_state and the plan [0, 0], and has the INSTANCE_FIELDS of its kind (a site
    content record its clutter_kind, subkind, obb centred on the plan and box)."""
    names = [f"name of storey {k}" for k in range(len(states))] if names is None else list(names)
    given = [copy.deepcopy(mixed[k]) if k < len(mixed) else None for k in range(len(states))]
    cast = [state in SLAB_CAST for state in states]
    ground = states[0] if states else None                   # the state of storey 0
    counts = [("element", n) for n in elements] + [("clutter", n) for n in clutter] + [("prop", n) for n in props]
    return {"scene": P.SCENE_ID, "combo": combo, "frame": frame,
            "draw": frame // FRAMES_PER_DRAW if draw is None else draw, "mode": mode,
            "camera": {"pose": dict(POSE), "intrinsics": dict(C.INTRINSICS, fx=fx), "exposure": exposure},
            "storeys": [{"index": k, "name": names[k], "state": state, "slab_above": cast[k],
                         "floor": k == 0 or cast[k - 1], "mixed": copy.deepcopy(given[k])}
                        for k, state in enumerate(states)],
            "scene_draw": {"seeds": dict(DRAW_SEEDS if seeds is None else seeds), "sun_elevation": 45.0,
                           "sun_azimuth": 120.0, "clutter_density": 1.5, "requested": list(states), "mixed": given},
            "instances": [{"id": i, "group": i, "kind": kind, "pixels": n, "storey": 0, "storey_state": ground,
                           "plan": [0.0, 0.0], **copy.deepcopy(INSTANCE_FIELDS[kind])}
                          for i, (kind, n) in enumerate(counts)],
            "files": {name: meta_sha(name) for name in IMAGES}}


@pytest.fixture(autouse=True)
def fresh_confirmed(monkeypatch):
    """Every test starts with no confirmed dataset."""
    monkeypatch.setattr(P, "CONFIRMED", set())


def raise_(error):
    """Raise error, so that a lambda can raise: lambda app: raise_(RuntimeError("boom"))."""
    raise error


def import_closure(start: str) -> set:
    """The file names of start (a module of scripts/isaac, as "draw_usd.py") and of every scripts/isaac module that it
    imports, directly or through another module, imports inside functions included. The imports are read from the
    source (ast): "import a.b" and "from a.b import c" name the module a, and a relative import names none."""
    local = {os.path.basename(p)[:-3] for p in glob.glob(os.path.join(ISAAC_DIR, "*.py"))}

    def imports_of(name) -> set:
        with open(os.path.join(ISAAC_DIR, name), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                found.add(node.module.split(".")[0])
        return {module + ".py" for module in found & local}

    seen, todo = set(), [start]
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            todo.extend(imports_of(name))
    return seen


def loaded_on_import(module: str, names) -> list:
    """The names among names (top-level module names) that sys.modules holds after a fresh project Python
    (sys.executable -B) has imported module from scripts/isaac, sorted; AssertionError with the child's stderr when the
    import fails. The viewer's test files use it, since they may not start a process themselves (M3 Task 15)."""
    code = (f"import sys; sys.path.insert(0, sys.argv[1]); import {module}; "
            f"print(sorted(name for name in {tuple(names)!r} if name in sys.modules))")
    done = subprocess.run([sys.executable, "-B", "-c", code, ISAAC_DIR], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return ast.literal_eval(done.stdout.strip())


def element(id, role, storey, obb=None, z0=0.0, z1=3.0, footprint=None, holes=()):  # noqa: A002 (scene.json's key)
    """A scene element as states and parts read it: an object with scene_pkg.Element's fields id, role, storey, z0,
    z1, obb, footprint (a ring of (x, y) points, or None) and holes (a tuple of such rings)."""
    return types.SimpleNamespace(id=id, role=role, storey=storey, z0=z0, z1=z1, obb=obb, footprint=footprint,
                                 holes=holes)


@pytest.fixture(autouse=True)
def _temp_settings_put_back(monkeypatch):
    """Every test: TMP, TEMP and tempfile.tempdir are put back after it as they were before it, whatever its code set
    (isaac_app.run_session sets them for an Isaac run; M2 minor 85)."""
    keep_temp_settings(monkeypatch)


def keep_temp_settings(monkeypatch):
    """Have monkeypatch record TMP, TEMP and tempfile.tempdir as they are now, so that its teardown puts them back
    after isaac_app.run_session has set them for an Isaac run; a variable that is not set is removed again."""
    for name in ("TMP", "TEMP"):
        value = os.environ.get(name)
        monkeypatch.setenv(name, "" if value is None else value)
        if value is None:
            monkeypatch.delenv(name)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)


def box_vertices(cx, cy, hx, hy, z0, z1, yaw=0.0):
    """A closed box as geometry.bin rows, (36, 8) float32: 12 triangles wound counter-clockwise seen from outside,
    flat outward normals, and uv box-projected in metres as CONTRACT.md says (the dominant normal axis picks the plane,
    (y, z) for x, (x, z) for y, (x, y) for z; a tie goes to the first axis, as in bim_scene.py). The plan rectangle has
    the centre (cx, cy) and the half-lengths hx along (cos yaw, sin yaw) and hy across it; it runs from z0 up to z1."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    v = np.array([-u[1], u[0]])
    plan = [np.array([cx, cy]) + a * hx * u + b * hy * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    corners = np.array([[x, y, z] for z in (z0, z1) for x, y in plan], float)  # bottom 0-3, top 4-7: ccw from above
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces += [(i, j, 4 + j), (i, 4 + j, 4 + i)]                            # the side along the edge i -> j
    faces += [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]                       # bottom, top
    p = corners[np.array(faces)]                                                # (12, 3, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    dom = np.abs(n).argmax(axis=1)
    uv = np.empty((12, 3, 2))
    for axis, plane in ((0, [1, 2]), (1, [0, 2]), (2, [0, 1])):
        uv[dom == axis] = p[dom == axis][:, :, plane]
    return np.concatenate([p, np.repeat(n[:, None, :], 3, axis=1), uv], axis=2).reshape(36, 8).astype(np.float32)


def element_record(id, role, storey, first, count, z0, z1, obb=None, guid=None):  # noqa: A002 (scene.json's key)
    """A scene.json element with every CONTRACT.md key. footprint and holes are null: no plan polygon is known here."""
    return {"id": id, "guid": f"g{id}" if guid is None else guid, "ifc": IFC_OF_ROLE[role], "role": role,
            "storey": storey, "z0": z0, "z1": z1, "obb": None if obb is None else dict(obb), "geom": [first, count],
            "footprint": None, "holes": None}


def write_draw_package(folder):
    """Write the synthetic scene package of the draw stages into folder (write_package, storeys 0 and 1 with floor_top
    0 and 3) and return the folder as a string. Five elements over box geometry: 0 is storey 0's floor slab, 4.8 x
    3.6 m with its footprint; 1 a 0.4 x 0.4 m column at (0.6, 0.6) and 2 a 2.4 m wall along y at x = 3.6, both on
    storey 0 from 0 to 2.8 m; 3 storey 1's slab, 2.4 x 2.4 m from 2.8 to 3 m, whose footprint has a 0.4 m square hole
    (DRAW_HOLE); 4 a storey-1 beam along x under it, from 2.5 to 3 m. While storey 0 is formwork_deck, the deck stands
    under element 3 and round element 4, and two props stand on element 0: the column blocks one grid point under
    element 3 and the hole another."""
    column = {"cx": 0.6, "cy": 0.6, "ux": 1.0, "uy": 0.0, "a": 0.2, "b": 0.2}
    wall = {"cx": 3.6, "cy": 1.8, "ux": 0.0, "uy": 1.0, "a": 1.2, "b": 0.1}
    beam = {"cx": 1.2, "cy": 1.2, "ux": 1.0, "uy": 0.0, "a": 1.2, "b": 0.15}
    records = [element_record(0, "slab", 0, 0, 36, -0.2, 0.0), element_record(1, "column", 0, 36, 36, 0.0, 2.8, column),
               element_record(2, "wall", 0, 72, 36, 0.0, 2.8, wall), element_record(3, "slab", 1, 108, 36, 2.8, 3.0),
               element_record(4, "beam", 1, 144, 36, 2.5, 3.0, beam)]
    records[0].update(footprint=[list(p) for p in DRAW_FLOOR], holes=[])
    records[3].update(footprint=[list(p) for p in DRAW_CEILING], holes=[[list(p) for p in DRAW_HOLE]])
    boxes = [box_vertices(2.4, 1.8, 2.4, 1.8, -0.2, 0.0), box_vertices(0.6, 0.6, 0.2, 0.2, 0.0, 2.8),
             box_vertices(3.6, 1.8, 0.1, 1.2, 0.0, 2.8), box_vertices(1.2, 1.2, 1.2, 1.2, 2.8, 3.0),
             box_vertices(1.2, 1.2, 1.2, 0.15, 2.5, 3.0)]
    return write_package(folder, records, np.concatenate(boxes))


def draw_record(states, mixed=(), seeds=None, combo=900, draw=0, frame=None, dataset="ds"):
    """An M2 frames.json record (frame_ref.select_draws) of one frame of a scene draw, from meta() of the states with
    mixed and seeds: dataset, combo, frame (by default draw x FRAMES_PER_DRAW, the draw's first frame), key, mode,
    pose, draw (its key, as in "c900_d00"), exposure, storeys (frame_ref.STOREY_FIELDS, no name) and scene_draw
    (frame_ref.DRAW_FIELDS). The image and pixel fields are left out."""
    frame = draw * FRAMES_PER_DRAW if frame is None else frame
    m = meta(states, mixed=mixed, seeds=seeds, combo=combo, frame=frame, draw=draw)
    return {"dataset": dataset, "combo": combo, "frame": frame, "key": f"c{combo:03d}_f{frame:04d}", "mode": m["mode"],
            "pose": m["camera"]["pose"], "draw": f"c{combo:03d}_d{draw:02d}", "exposure": m["camera"]["exposure"],
            "storeys": [{f: s[f] for f in ("index", "state", "slab_above", "floor", "mixed")} for s in m["storeys"]],
            "scene_draw": {f: m["scene_draw"][f] for f in ("seeds", "sun_elevation", "sun_azimuth", "clutter_density",
                                                           "requested", "mixed")}}


def write_texture_sets(folder) -> str:
    """Write a small texture bake into the new folder folder, as Task 10's textures.py lays it out, and return the
    path of its textures.json as a string: for each set of TEXTURE_TILES and each map of TEXTURE_SPACES a 4 x 4 RGBA
    PNG <set>_<map>.png (cv2, from BGRA) whose bytes differ from every other map's, and textures.json {"sets": [{"set",
    "seed", "n", "tile_m", "maps": {map: {"png", "sha256_rgba", "sha256_png", "colour_space"}}}], "materials",
    "versions", "code"}, each file created new."""
    import cv2
    folder = str(folder)
    os.makedirs(folder)
    sets = []
    for s, (name, tile) in enumerate(TEXTURE_TILES.items()):
        maps = {}
        for m, (kind, space) in enumerate(TEXTURE_SPACES.items()):
            rgba = np.full((4, 4, 4), 255, np.uint8)
            rgba[..., 0], rgba[..., 1] = 10 * s + 1, 50 * m + 1
            rgba[..., 2] = np.arange(16, dtype=np.uint8).reshape(4, 4)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
            assert ok
            with open(os.path.join(folder, f"{name}_{kind}.png"), "xb") as f:
                f.write(buf.tobytes())
            maps[kind] = {"png": f"{name}_{kind}.png", "sha256_rgba": hashlib.sha256(rgba.tobytes()).hexdigest(),
                          "sha256_png": hashlib.sha256(buf.tobytes()).hexdigest(), "colour_space": space}
        sets.append({"set": name, "seed": 11 + 10 * s, "n": 4, "tile_m": tile, "maps": maps})
    path = os.path.join(folder, "textures.json")
    with open(path, "x", encoding="utf-8") as f:
        json.dump({"sets": sets, "materials": {}, "versions": {}, "code": {}}, f, indent=1)
    return path


def write_pbr_sets(folder, full=False) -> str:
    """Write a small bake of the realistic look into the new folder folder, as Task 10's pbr_bake.py lays it out, and
    return the path of its pbr.json as a string: the maps that the base scene's looks read (with full, those of every
    record that pbr.REALISTIC names, for the site layers and the parts), each a 4 x 4 RGBA PNG (cv2, from BGRA) whose
    bytes differ from every other map's: the colour maps of the records that pbr.REALISTIC names for the texture sets
    of TEXTURE_TILES and slab_dirt_0 to slab_dirt_2, and the packed and normal maps of their families, each
    at the three wear levels; pbr.json {"seed", "sets" (pbr_bake's entries: name, wear, kind,
    png, sha256_rgba, sha256_png, colour_space, tile_m (pbr_bake.FAMILIES' tile of the family), n, mean_linear),
    "records" (pbr.RECORDS as dicts), "realistic" (pbr.REALISTIC), "scales" (record i of the sets, wear w: (0.5 +
    i / 100 + w / 1000, 1, 1, 1)), "coverage", "code" (today's hashes of pbr.py and pbr_bake.py), "versions"}, each
    file new."""
    import cv2
    import pbr
    import pbr_bake
    tiles = {name: family.tile_m for name, family in pbr_bake.FAMILIES.items()}
    folder = str(folder)
    os.makedirs(folder)
    named = pbr.REALISTIC if full else (*TEXTURE_TILES, "slab_dirt_0")
    keys = list(dict.fromkeys(pbr.REALISTIC[k] for k in named))
    families = list(dict.fromkeys(pbr.RECORDS[k].family for k in keys))
    sets, scales, count = [], {}, 0
    for wear_i, wear in enumerate(("v0", "v1", "v2")):
        maps = [(k, "colour") for k in keys] + [(f, kind) for f in families for kind in ("packed", "normal")]
        for name, kind in maps:
            family = pbr.RECORDS[name].family if kind == "colour" else name
            rgba = np.full((4, 4, 4), 255, np.uint8)
            rgba[..., 0], rgba[..., 1] = count % 250 + 1, 7 * wear_i + 1 + count // 250
            rgba[..., 2] = np.arange(16, dtype=np.uint8).reshape(4, 4)
            count += 1
            ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
            assert ok
            png = f"{name}_{wear}_{kind}.png"
            with open(os.path.join(folder, png), "xb") as f:
                f.write(buf.tobytes())
            sets.append({"name": name, "wear": wear, "kind": kind, "png": png,
                         "sha256_rgba": hashlib.sha256(rgba.tobytes()).hexdigest(),
                         "sha256_png": hashlib.sha256(buf.tobytes()).hexdigest(),
                         "colour_space": "sRGB" if kind == "colour" else "raw", "tile_m": tiles[family], "n": 4,
                         "mean_linear": [0.5, 0.5, 0.5]})
    for i, key in enumerate(keys):
        scales[key] = {wear: [0.5 + i / 100 + w / 1000, 1.0, 1.0, 1.0] for w, wear in enumerate(("v0", "v1", "v2"))}
    code = {}
    for name in ("pbr.py", "pbr_bake.py"):
        with open(os.path.join(ISAAC_DIR, name), "rb") as f:
            code[name] = hashlib.sha256(f.read()).hexdigest()[:16]
    index = {"seed": 20261208, "sets": sets, "records": {k: r._asdict() for k, r in pbr.RECORDS.items()},
             "realistic": dict(pbr.REALISTIC), "scales": scales, "coverage": {}, "code": code, "versions": {}}
    path = os.path.join(folder, "pbr.json")
    with open(path, "x", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    return path


def write_package(folder, elements, vertices, **scene_over):
    """Write geometry.bin and a scene.json with every CONTRACT.md top-level key into folder (made when missing) and
    return the folder as a string. scene_over replaces top-level keys (a twin case passes source={"twin": {...}})."""
    folder = str(folder)
    os.makedirs(folder, exist_ok=True)
    v = np.ascontiguousarray(vertices, dtype="<f4")
    xyz = v[:, :3].astype(float)
    top = max((e["storey"] for e in elements), default=0)
    scene = {"format": "cmp728-sim3d-scene/1", "units": "m",
             "source": {"ifc": "test.ifc", "sha256": "0" * 64, "building": "test", "cluster": 0,
                        "cluster_kind": "structural"},
             "frame": {"world_origin": [0.0, 0.0], "rotation_rad": 0.0},
             "storeys": [{"index": k, "name": f"Level {k + 1}", "elevation": 3.0 * k, "next_elevation": 3.0 * k + 3.0,
                          "floor_top": 3.0 * k, "soffit": 3.0 * k + 2.7} for k in range(top + 1)],
             "elements": list(elements),
             "geometry": {"file": "geometry.bin", "vertex_count": len(v), "layout": LAYOUT},
             "bounds": {"min": xyz.min(axis=0).tolist(), "max": xyz.max(axis=0).tolist()},
             "start": {"storey": 0, "x": 0.0, "y": 0.0, "psi": 0.0},
             "notes": {}}
    scene.update(scene_over)
    v.tofile(os.path.join(folder, "geometry.bin"))
    with open(os.path.join(folder, "scene.json"), "w", encoding="utf-8") as f:
        json.dump(scene, f)
    return folder


# M3 Task 3: the synthetic scenes and cases of clutter.py and node/clutter_ref.mjs

CLUTTER_SCENE_SEED = 20261129                               # the page's SEED, the cases' scene (geometry) seed
CLUTTER_MIXED = {"share": 0.5, "frontDir": 0.3, "frontSeed": 7, "halfShare": 0.3}   # a stripping storey's settings
CLUTTER_KEEP_OUT = [{"storey": 0, "x": 15.0, "y": 10.0, "r": 3.0}, {"x": 35.0, "y": 5.0, "r": 2.0},
                    {"storey": 1.5, "x": 30.0, "y": 10.0, "r": 1.0},           # no integer storey: every storey
                    {"x": "abc", "y": 1.0, "r": 1.0}, {"x": 1.0, "y": 1.0, "r": 0}, None]   # dropped


def rect_ring(x0, y0, x1, y1, clockwise=False) -> tuple:
    """The ring of the rectangle [x0, x1] x [y0, y1] as (x, y) points, counter-clockwise (clockwise for a hole)."""
    ring = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return tuple(reversed(ring)) if clockwise else ring


def box_obb(cx, cy, a, b, ux=1.0, uy=0.0) -> dict:
    """A scene.json obb: centre (cx, cy), axis (ux, uy), half-lengths a along it and b across."""
    return {"cx": cx, "cy": cy, "ux": ux, "uy": uy, "a": a, "b": b}


def clutter_scene(variant=0, seed=None):
    """A synthetic two-storey scene as clutter.Scene. Storey 0 (floor_top 0, soffit 3.35, or 1.9 in variant 2) holds a
    30 x 20 m level slab (id 0) with a 2 x 3 m hole, a 10 x 20 m level slab beside it sharing the seam x = 30 (id 1), a
    slab lowered 0.1 m along its far side (id 2), a canopy slab 1.5 to 1.7 m above the floor (id 3), four columns
    (ids 4 to 7) and a wall (id 8). Storey 1 (floor_top 3.6, soffit 6.95) holds the ceiling slab of storey 0 (id 9),
    a beam under it (id 10), a column (id 11) and a page prop (id 12, role other with prop True). seed is
    scene.json's seed."""
    import clutter
    storeys = [{"index": 0, "elevation": 0.0, "next_elevation": 3.6, "floor_top": 0.0,
                "soffit": 1.9 if variant == 2 else 3.35},
               {"index": 1, "elevation": 3.6, "next_elevation": 7.2, "floor_top": 3.6, "soffit": 6.95}]
    els = [element(0, "slab", 0, None, z0=-0.25, z1=0.0, footprint=rect_ring(0.0, 0.0, 30.0, 20.0),
                   holes=(rect_ring(10.0, 8.0, 12.0, 11.0, clockwise=True),)),
           element(1, "slab", 0, None, z0=-0.25, z1=0.0, footprint=rect_ring(30.0, 0.0, 40.0, 20.0)),
           element(2, "slab", 0, None, z0=-0.35, z1=-0.1, footprint=rect_ring(0.0, 20.0, 10.0, 26.0)),
           element(3, "slab", 0, None, z0=1.5, z1=1.7, footprint=rect_ring(20.0, 5.0, 24.0, 9.0)),
           *(element(4 + i, "column", 0, box_obb(x, y, 0.2, 0.2), z0=0.0, z1=3.35)
             for i, (x, y) in enumerate(((5.0, 5.0), (15.0, 5.0), (25.0, 15.0), (35.0, 10.0)))),
           element(8, "wall", 0, box_obb(20.0, 15.0, 3.0, 0.1), z0=0.0, z1=3.35),
           element(9, "slab", 1, None, z0=3.35, z1=3.6, footprint=rect_ring(0.0, 0.0, 40.0, 20.0)),
           element(10, "beam", 1, box_obb(20.0, 10.0, 10.0, 0.15), z0=2.9, z1=3.35),
           element(11, "column", 1, box_obb(10.0, 10.0, 0.2, 0.2), z0=3.6, z1=6.95),
           element(12, "other", 1, box_obb(30.0, 15.0, 0.08, 0.08), z0=3.6, z1=6.95)]
    els[12].prop = True
    return clutter.Scene(storeys, tuple(els), seed)


def scene_json(scene) -> dict:
    """scene (clutter.Scene) as the scene.json object that clutter.js reads: storeys, elements (id, role, storey, z0,
    z1, obb, footprint and holes as lists of [x, y] lists, and prop or clutter where True) and seed."""
    def ring(r):
        return None if r is None else [[x, y] for x, y in r]

    def one(e):
        out = {"id": e.id, "role": e.role, "storey": e.storey, "z0": e.z0, "z1": e.z1, "obb": e.obb,
               "footprint": ring(e.footprint), "holes": [ring(h) for h in (e.holes or ())]}
        out.update({key: True for key in ("prop", "clutter") if getattr(e, key, False) is True})
        return out
    return {"storeys": scene.storeys, "elements": [one(e) for e in scene.elements], "seed": scene.seed}


class ClutterCase(NamedTuple):
    """One clutterLayout case: the scene, the draw's requested states, mixed settings and scene seed, the ids that
    exist whatever the states, and the options clutter.js gets."""
    scene: object
    requested: tuple
    mixed: tuple
    scene_seed: object
    exists: tuple
    node_opts: dict

    @property
    def eff(self):
        """The draw's effective states (states.effective_for_draw over the scene's storeys)."""
        import states
        return states.effective_for_draw(self.scene.elements, len(self.scene.storeys), list(self.requested),
                                         list(self.mixed), self.scene_seed)

    @property
    def opts(self) -> dict:
        """The options of clutter.clutter_layout: clutter.js's, with "exists"."""
        return {**self.node_opts, "exists": list(self.exists)}

    def node_case(self) -> dict:
        """The case of clutter_ref.mjs: {"fn": "raw", "args": [scene, requested, mixed, sceneSeed, exists, opts]}."""
        return {"fn": "raw", "args": [scene_json(self.scene), list(self.requested), list(self.mixed),
                                      self.scene_seed, list(self.exists), self.node_opts]}


def clutter_cases(kinds):
    """The cases of the clutter tests, each with opts kinds (so that only those kinds are built): on the three
    clutter_scene variants (concrete storeys; storey 0 stripping with CLUTTER_MIXED; storey 0's soffit 1.9 m above its
    floor), seeds 0 to 59 at densities 0, 0.6, 1.5, "3" and None, densities 50 and 60 on seeds 0 to 4, and
    CLUTTER_KEEP_OUT with firstId 1000 or 1.5 on seeds 0 to 9 at density 1.5; then on variant 0 kinds with an unknown
    name and excludeKinds, onlyStoreys, skipPropStoreys [0, 1] with storey 1 at starter_bars (its prop element named
    in exists or not), a scene seed in opts, and a draw without a scene seed on a scene with its own seed."""
    kinds = list(kinds)
    concrete = ("concrete", "concrete")
    for variant, requested, mixed in ((0, concrete, ()), (1, ("stripping", "concrete"), (CLUTTER_MIXED, None)),
                                      (2, concrete, ())):
        scene = clutter_scene(variant)
        for seed in range(60):
            for density in (0, 0.6, 1.5, "3", None):
                yield ClutterCase(scene, requested, mixed, CLUTTER_SCENE_SEED, (),
                                  {"kinds": kinds, "seed": seed, "density": density})
        for seed in range(5):
            for density in (50, 60):
                yield ClutterCase(scene, requested, mixed, CLUTTER_SCENE_SEED, (),
                                  {"kinds": kinds, "seed": seed, "density": density})
        for seed in range(10):
            yield ClutterCase(scene, requested, mixed, CLUTTER_SCENE_SEED, (),
                              {"kinds": kinds, "seed": seed, "density": 1.5, "keepOut": CLUTTER_KEEP_OUT,
                               "firstId": 1000 if seed % 2 == 0 else 1.5})
    scene = clutter_scene(0)
    yield ClutterCase(scene, concrete, (), CLUTTER_SCENE_SEED, (),
                      {"kinds": [*kinds, "no_such_kind"], "excludeKinds": ["debris", 7], "seed": 3, "density": 3})
    yield ClutterCase(scene, concrete, (), CLUTTER_SCENE_SEED, (),
                      {"kinds": kinds, "onlyStoreys": ["1"], "seed": 4, "density": 3})
    for exists in ((12,), ()):
        yield ClutterCase(scene, ("concrete", "starter_bars"), (), CLUTTER_SCENE_SEED, exists,
                          {"kinds": kinds, "skipPropStoreys": [0, 1], "seed": 5, "density": 3})
    yield ClutterCase(scene, concrete, (), CLUTTER_SCENE_SEED, (),
                      {"kinds": kinds, "sceneSeed": "abc", "seed": 6, "density": 3})
    yield ClutterCase(clutter_scene(0, seed=7), concrete, (), None, (), {"kinds": kinds, "seed": 8, "density": 3})


# M3 Task 12: the synthetic package of the site layers

SITE_COLUMNS = ((5.0, 5.0), (25.0, 5.0), (5.0, 15.0), (25.0, 15.0))
# the site layers' synthetic draws as (requested states, mixed settings, clutter density), with DRAW_SEEDS: deck,
# storey 0 formwork_deck (the deck under both parts of storey 1's split slab and the page's props on the floor); site,
# both storeys concrete at density 3, which places every kind but the prop field and every added kind
SITE_DRAWS = {"deck": (("formwork_deck", "empty"), (), 1.5), "site": (("concrete", "concrete"), (), 3.0)}


def write_site_package(folder):
    """Write the site layers' synthetic package into folder (write_package, storeys 0 and 1 with floor_top 0 and 3)
    and return the folder as a string: element 0 storey 0's floor slab, 30 x 20 m from -0.2 to 0 m with its footprint;
    1 to 4 columns 0.4 x 0.4 m at SITE_COLUMNS from 0 to 2.8 m; 5 and 6 storey 1's slab split into two parts from 2.8
    to 3 m, 5 the half x < 15 with its box geometry, 6 the half x > 15 with count 0 (guid "g5#1"), each with its
    footprint."""
    def ring(x0, y0, x1, y1):
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    records = [element_record(0, "slab", 0, 0, 36, -0.2, 0.0)]
    boxes = [box_vertices(15.0, 10.0, 15.0, 10.0, -0.2, 0.0)]
    for i, (x, y) in enumerate(SITE_COLUMNS, start=1):
        obb = {"cx": x, "cy": y, "ux": 1.0, "uy": 0.0, "a": 0.2, "b": 0.2}
        records.append(element_record(i, "column", 0, 36 * i, 36, 0.0, 2.8, obb))
        boxes.append(box_vertices(x, y, 0.2, 0.2, 0.0, 2.8))
    records.append(element_record(5, "slab", 1, 180, 36, 2.8, 3.0))
    boxes.append(box_vertices(7.5, 10.0, 7.5, 10.0, 2.8, 3.0))
    records.append(element_record(6, "slab", 1, 216, 0, 2.8, 3.0, guid="g5#1"))
    records[0].update(footprint=ring(0.0, 0.0, 30.0, 20.0), holes=[])
    records[5].update(footprint=ring(0.0, 0.0, 15.0, 20.0), holes=[])
    records[6].update(footprint=ring(15.0, 0.0, 30.0, 20.0), holes=[])
    return write_package(folder, records, np.concatenate(boxes))


def site_draw(name, **over) -> dict:
    """draw_record of the site layers' synthetic draw name (SITE_DRAWS); over goes to draw_record."""
    requested, mixed, density = SITE_DRAWS[name]
    record = draw_record(list(requested), mixed=list(mixed), **over)
    record["scene_draw"]["clutter_density"] = density
    return record
