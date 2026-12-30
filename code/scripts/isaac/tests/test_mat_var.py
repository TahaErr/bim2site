"""M5 Tasks 8 and 22: material variety (mat_var.py), design 5.8 and 5.12 (item 6).

Per draw and seeded, each material key of the realistic look takes one candidate, M3's own material or one texture
set of its family, and a tint and a roughness scale within the plan's author ranges (choose); the roughness scale is
capped at 1 over the candidate's 99th percentile roughness (Task 22), and the film key takes M3's film material alone.
Since the user's decision of 13 Dec 2026 (Task 22's option B) M3's material is drawn at a scale of
at most 1 where the roughness it renders at the scale 1 (its stored map's times its packed red scale) has its 99th
percentile above 1, which in M3's base is every key but film; film and the texture sets keep the cap. intake first
converts a CC0 texture set into the pipeline's three maps: colour in sRGB at 8 bits, a packed map with
roughness in red and metallic in blue (green and alpha 0, as M3's bake packs it) and a normal map in the project's
OpenGL convention (+Y, pbr_bake.py), the green channel flipped for a DirectX map; it records the set's real-world tile
size in metres and its roughness, the 99th percentile among it. m3_sets reads M3's own material of each key from M3's
base scene. write_layer writes a draw's material layer: UsdPreviewSurface graphs of its own (a set's maps, or M3's
material as M3's base defines it with the colour scaled by the multiplier and the roughness by the scale) and binding
overs on whole meshes, as M3's floor dirt binds whole slabs; a slab whose set is M3's takes its dirt level's material,
so that it keeps M3's dirt. expect gives what the read-back of a colour pass's stage must find.

The tests use synthetic texture sets written into pytest's temp folder under the names of the ten approved sets (no
downloaded file is read), synthetic M3 records where choose alone is tested, and, read only, M3's base scene with its
maps and the built M5 stages of plan aksam1212's draws c040_d02, c052_d09 and c000_d00. The expected values (the
brief's FAMILIES and ranges, the candidate list's tile sizes, the material key of each element role and part, M3's
material of each key) are literals here; none is read from mat_var.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re

import cv2
import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade

import draw_usd as D
import look
import m5_paths as M5P
import m5_stages
import mat_var as M
import paths as P
import render_frames
import site_usd as SU
from conftest import import_closure, needs_stage

FAMILIES = {"concrete": ("concrete", "beam", "slab"), "soil": ("soil",), "plywood": ("film", "raw"),
            "timber": ("soldier",), "rebar": ("tie", "bar")}
KEYS = ("concrete", "beam", "slab", "soil", "film", "raw", "soldier", "tie", "bar")
FAMILY = {key: family for family, keys in FAMILIES.items() for key in keys}
# the ten approved sets: family and real-world tile in metres (task-12-candidates.md, section 2a)
SETS = {"concrete_wall_009": ("concrete", 1.805), "concrete_layers": ("concrete", 1.55),
        "plywood": ("plywood", 0.5), "oriented_strand_board": ("plywood", 2.51),
        "raw_plank_wall": ("timber", 1.87), "raw_wooden_floor_01": ("timber", 2.0),
        "rust_coarse_01": ("rebar", 2.2), "rusty_metal_05": ("rebar", 1.25),
        "gravel_ground_01": ("soil", 3.0), "dirt": ("soil", 2.0)}
LUMA = (0.2126, 0.7152, 0.0722)                # BT.709 luminance weights
# the material key of each element role and part (look.MATERIALS: their texture sets and the parts' own names)
ROLE_KEY = {"column": "concrete", "wall": "concrete", "beam": "beam", "stair": "beam", "other": "beam",
            "slab": "slab"}
PART_KEY = {"kicker": "concrete", "soldier": "soldier", "tie": "tie", "bar": "bar"}
# M3's own material of each key in M5's stages: the base's realistic material of its texture set, and for slabs the
# floor dirt levels that M5's stages bind (Task 22)
M3_MATERIALS = {"concrete": ("concrete",), "beam": ("beam",), "slab": ("slab_dirt_0", "slab_dirt_1", "slab_dirt_2"),
                "soil": ("soil",), "film": ("film",), "raw": ("raw",), "soldier": ("timber",), "tie": ("rebar",),
                "bar": ("rebar",)}
KINDS = ("colour", "packed", "normal")
MATERIALS = "/World/Looks/MatVar"
PLAN, DATASET = "aksam1212", "gercekci-v2"
# c040_d02: panels, soldiers, ties, bars and kickers; c052_d09: decks and props, no tie, bar or kicker; c000_d00:
# no part at all
DRAWS = ("c040_d02", "c052_d09", "c000_d00")
STAGES = "D:/isaac/out/m5/stages"
BASE = m5_stages.BASE_MANIFEST                 # M3's base scene manifest, read only
URL = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k"
LICENCE = "CC0 (Poly Haven, https://polyhaven.com/license)"
NEEDS_BASE = needs_stage(BASE)


def built_marks(draw) -> list:
    """The skip marks of a test that needs the built M5 draw (read only), its plan and M3's base scene manifest."""
    return [needs_stage(f"{STAGES}/{DATASET}/{draw}/build.json"), needs_stage(m5_stages.BASE_MANIFEST),
            needs_stage(os.path.join(P.PROJECT, "work", "out", "samedata", "plans", PLAN + ".json"))]


def needs_built(draw):
    """Skip the test without the built M5 draw, its plan or M3's base scene manifest."""
    def wrap(test):
        for mark in built_marks(draw):
            test = mark(test)
        return test
    return wrap


# ------------------------------------------------------------------------------------------------ synthetic sets

def jpg(rgb_or_grey) -> bytes:
    """The JPEG bytes of an RGB (h, w, 3) or grey (h, w) uint8 image."""
    image = rgb_or_grey if rgb_or_grey.ndim == 2 else cv2.cvtColor(rgb_or_grey, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return buf.tobytes()


def decoded(data: bytes, grey=False) -> np.ndarray:
    """A JPEG's pixels as an 8-bit decoder gives them: grey (h, w), or RGB (h, w, 3)."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE if grey else cv2.IMREAD_COLOR)
    return image if grey else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def png_rgba(path) -> np.ndarray:
    """The RGBA pixels of a 4-channel PNG file."""
    image = cv2.imdecode(np.frombuffer(read(path), np.uint8), cv2.IMREAD_UNCHANGED)
    assert image is not None and image.dtype == np.uint8 and image.shape[2] == 4
    return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)


def read(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def file_sha(path) -> str:
    return hashlib.sha256(read(path)).hexdigest()


def tree(root) -> dict:
    """{path relative to root: sha256} of every file under root."""
    found = {}
    for folder, _, names in os.walk(root):
        for name in names:
            found[os.path.relpath(os.path.join(folder, name), root)] = file_sha(os.path.join(folder, name))
    return found


def images(seed, size=32, rough=None, normal=None) -> dict:
    """The synthetic maps of a set: {"diff": RGB, "rough": grey, "nor": RGB}; rough a constant (an int), a grey map of
    the size (an array) or random (None)."""
    rng = np.random.default_rng(seed)
    if normal is None:
        normal = np.stack([rng.integers(90, 166, (size, size)), rng.integers(70, 186, (size, size)),
                           rng.integers(236, 256, (size, size))], axis=-1).astype(np.uint8)
    if isinstance(rough, np.ndarray):
        grey = rough
    else:
        grey = (np.full((size, size), rough, np.uint8) if rough is not None
                else rng.integers(30, 220, (size, size)).astype(np.uint8))
    return {"diff": rng.integers(20, 236, (size, size, 3)).astype(np.uint8), "rough": grey, "nor": normal}


def block_roughness(size=128) -> np.ndarray:
    """A roughness map of 128 (0.502) with one 8 x 8 block of 255 (1.0) on the JPEG block grid, 0.39 % of its texels,
    so that its largest roughness is about 1 and its 99th percentile about 0.5."""
    rough = np.full((size, size), 128, np.uint8)
    rough[16:24, 16:24] = 255
    return rough


def write_source_set(name, seed, convention="gl", **kw) -> list:
    """Write a synthetic Poly Haven set into m5_folder("assets", "textures", name), files named as Poly Haven names
    them (<name>_diff_2k.jpg, <name>_rough_2k.jpg, <name>_nor_<convention>_2k.jpg), and return their download
    record items."""
    folder = os.path.join(M5P.m5_folder("assets", "textures"), name)
    os.makedirs(folder)
    items = []
    for part, image in images(seed, **kw).items():
        file = f"{name}_{part}_{convention}_2k.jpg" if part == "nor" else f"{name}_{part}_2k.jpg"
        data = jpg(image)
        with open(os.path.join(folder, file), "wb") as f:
            f.write(data)
        items.append({"kind": "textures", "id": name, "name": file, "url": f"{URL}/{name}/{file}",
                      "path": P.posix(os.path.join(folder, file)), "bytes": len(data),
                      "sha256": hashlib.sha256(data).hexdigest(), "licence": LICENCE})
    return items


def write_downloads(items) -> str:
    """Write the download record work/out/isaac/m5/records/downloads.json (under the patched OUT_DIR)."""
    folder = M5P.m5_folder("records")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "downloads.json")
    with open(path, "wb") as f:
        f.write(P.json_bytes({"format": "m5-downloads/1", "approved": "test", "items": items}))
    return path


def source_folder(name) -> str:
    return os.path.join(M5P.m5_folder("assets", "textures"), name)


def intake_folder(name) -> str:
    return M5P.m5_folder("assets", "textures", "intake", name)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """M5's roots in pytest's temp folder: paths.OUT_DIR tmp/out and paths.ISX_OUT tmp/isx."""
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    return tmp_path


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    """The ten approved sets, synthetic, taken in by intake in a temp folder (dirt's roughness a constant 255, so that
    its 99th percentile and largest roughness are 1; concrete_layers' block_roughness, 128 x 128, so that its largest
    roughness is about 1 and its 99th percentile about 0.5): {"records": {name: intake's record}, "by_family":
    load_sets()}."""
    root = tmp_path_factory.mktemp("mat_var_sets")
    special = {"dirt": {"rough": 255}, "concrete_layers": {"rough": block_roughness(), "size": 128}}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(P, "OUT_DIR", str(root / "out"))
        mp.setattr(P, "ISX_OUT", str(root / "isx"))
        items = []
        for i, name in enumerate(SETS):
            items += write_source_set(name, 100 + i, **special.get(name, {}))
        write_downloads(items)
        records = {name: M.intake(source_folder(name), family, name, False) for name, (family, _) in SETS.items()}
        by_family = M.load_sets()
    return {"records": records, "by_family": by_family}


def seeds(geometry) -> dict:
    return {"geometry": geometry, "plywood": 1889382428, "clutter": 3760390672}


def tinted(brightness, t) -> list:
    """The multipliers (1 + t, 1, 1 - t) at the BT.709 luminance brightness."""
    raw = (1.0 + t, 1.0, 1.0 - t)
    return [brightness * c / sum(w * v for w, v in zip(LUMA, raw)) for c in raw]


def synthetic_m3(p99=None, packed=None) -> dict:
    """M3's records in m3_sets' form for choose alone (no file is read): {key: record}, each key's materials named as
    M3_MATERIALS names them, with made-up maps, the 99th percentile roughness p99[name] (0.8 by default; the slab's
    dirt levels 0.9, 0.95 and 0.85, so that the slab's cap, 1 / 0.95, lies below the range's top) and the packed red
    scale packed[name] (1.5 by default, film's 0.79, as M3's base has them: 1.37 to 1.96, film 0.7862). So, as in M3's
    base, every key but film renders its 99th percentile roughness above 1 at the roughness scale 1 (0.8 x 1.5; the
    slab 0.95 x 1.5) and film below it (0.8 x 0.79)."""
    p99 = {"slab_dirt_0": 0.9, "slab_dirt_1": 0.95, "slab_dirt_2": 0.85, **(p99 or {})}
    packed = {"film": 0.79, **(packed or {})}
    found = {}
    for key, names in M3_MATERIALS.items():
        materials = {}
        for name in names:
            maps = {kind: {"path": f"D:/isaac/out/m3/pbr/{name}_{kind}.png",
                           "sha256": hashlib.sha256(f"{name} {kind}".encode()).hexdigest()} for kind in KINDS}
            materials[name] = {"pbr": f"{name}_record", "wear": "v1", "tile_m": 2.0,
                               "packed_scale": [packed.get(name, 1.5), 1.0, 1.0, 1.0], "ior": 1.5,
                               "nonvisual": ["concrete", "none", []], "maps": maps,
                               "roughness": {"p99": p99.get(name, 0.8)}}
        found[key] = {"format": "m5-m3-material/1", "name": "m3", "family": FAMILY[key], "key": key,
                      "materials": materials,
                      "roughness": {"p99": max(entry["roughness"]["p99"] for entry in materials.values())},
                      "base": {"manifest": P.posix(BASE), "manifest_sha256": "0" * 64}}
    return found


@pytest.fixture(scope="module")
def m3():
    """M3's own materials of the keys as m3_sets reads them from M3's base scene (read only)."""
    if not os.path.isfile(BASE):
        pytest.skip(f"M3's base scene manifest {BASE} missing")
    return M.m3_sets()


def find_seeds(sets, want, m3) -> dict:
    """The first draw seeds (geometry 0, 1, ...) whose choice from the sets and M3's records m3 satisfies want."""
    for geometry in range(20000):
        if want(M.choose(seeds(geometry), sets["by_family"], m3=m3)):
            return seeds(geometry)
    raise AssertionError("no seed found")


def new_but_film(choice) -> bool:
    """Every key but film, which takes M3's film material alone, takes a texture set."""
    return all(choice[key]["set"]["name"] != "m3" for key in KEYS if key != "film")


def slab_m3_others_new(choice) -> bool:
    return choice["slab"]["set"]["name"] == "m3" and all(choice[k]["set"]["name"] != "m3" for k in KEYS
                                                         if k not in ("slab", "film"))


def luminance_and_hue(m) -> tuple:
    """The BT.709 luminance of the multipliers m and their t, as (1 + t, 1, 1 - t) times a common factor."""
    return sum(w * v for w, v in zip(LUMA, m)), (m[0] - m[2]) / (m[0] + m[2])


# ------------------------------------------------------------------------------------------------ built draws

@pytest.fixture(scope="module")
def plan_draws():
    plan, _ = m5_stages.read_plan(PLAN)
    return {d["key"]: copy.deepcopy(d) for d in plan["draws"]}


def built_of(plan_draws, draw):
    return m5_stages.load_built(DATASET, plan_draws[draw])


def expected_keys(built) -> dict:
    """{mesh path: material key} of every mesh of the build that the material layer may bind, worked out here: each
    element that the stage draws (by its role), the ground, and each part whose material is a family's (panels and
    decks film or raw by look.plywood_film of the draw's plywood seed and the host, the others by their name)."""
    base, inset = built["base"]["content"], built["inset"]["content"]
    hidden = set(inset["hidden"])
    found = {e["path"]: ROLE_KEY[e["role"]] for e in base["elements"] if e["id"] not in hidden}
    found[base["ground"]["path"]] = "soil"
    plywood = built["plan_draw"]["scene_draw"]["seeds"]["plywood"]
    for path, value in inset["path_value"].items():
        if not path.startswith("/World/Parts/"):
            continue
        name = path.rsplit("/", 1)[1]
        if name in ("panel", "deck"):
            found[path] = "film" if look.plywood_film(plywood, value - 1) else "raw"
        elif name in PART_KEY:
            found[path] = PART_KEY[name]
    return found


def used_maps(choices, keys) -> set:
    """The map paths of the materials that keys define: their sets' maps, or M3's single material's for an M3 key."""
    found = set()
    for key in keys:
        record = choices[key]["set"]
        entries = list(record["materials"].values()) if record["name"] == "m3" else [record]
        assert len(entries) == 1, key
        found |= {entries[0]["maps"][kind]["path"] for kind in KINDS}
    return found


def layer_bindings(path) -> dict:
    """{prim path: binding target} of every material:binding relationship spec of the layer file path."""
    layer = Sdf.Layer.FindOrOpen(str(path))
    found = {}

    def visit(spec_path):
        spec = layer.GetObjectAtPath(spec_path)
        if isinstance(spec, Sdf.RelationshipSpec):
            assert spec.name == "material:binding", spec_path
            targets = list(spec.targetPathList.explicitItems)
            assert len(targets) == 1, spec_path
            found[str(spec.owner.path)] = str(targets[0])

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found


def composed(layer_path, stage_path) -> Usd.Stage:
    """The stage of a root layer whose sublayers are [layer_path, stage_path], strongest first, as a colour pass's
    root layer composes the material layer above the inset stage."""
    root = Sdf.Layer.CreateAnonymous(".usda")
    root.subLayerPaths = [P.posix(layer_path), P.posix(stage_path)]
    stage = Usd.Stage.Open(root)
    composed.held.append(root)                 # an anonymous layer expires with its last reference
    return stage


composed.held = []


def labelled(stage) -> dict:
    """{prim path: (sha256 of its float32 points, its class labels, its cmp:host or cmp:id)} of every prim of the
    composed stage that carries a class label."""
    found = {}
    for prim in stage.Traverse():
        attr = prim.GetAttribute("semantics:labels:class")
        if not attr or attr.Get() is None:
            continue
        points = np.ascontiguousarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype="<f4")
        host = next((prim.GetAttribute(name).Get() for name in ("cmp:host", "cmp:id") if prim.HasAttribute(name)),
                    None)
        found[str(prim.GetPath())] = (hashlib.sha256(points.tobytes()).hexdigest(), tuple(attr.Get()), host)
    return found


def plain(value):
    """A USD value as plain Python: an asset path as its path, a vector as a tuple of floats, a token array as a list
    of str, other values as they are."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Sdf.AssetPath):
        return value.path
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return [str(v) for v in value]


def graph(stage, path) -> dict:
    """The material at path of the composed stage as plain values, so that two materials compare input by input:
    {"material": {attribute name of the Material prim: its value, or its connections relative to the material},
    shader name: {"id", input name: its value, or (shader name, output name) of its connected source}} over every
    shader child."""
    prim = stage.GetPrimAtPath(path)
    assert prim.IsValid() and prim.GetTypeName() == "Material", path
    found = {"material": {}}
    for attr in prim.GetAttributes():
        sources = attr.GetConnections()
        found["material"][attr.GetName()] = ([str(s.MakeRelativePath(prim.GetPath())) for s in sources] if sources
                                             else plain(attr.Get()))
    for child in prim.GetChildren():
        shader = UsdShade.Shader(child)
        entry = {"id": shader.GetIdAttr().Get()}
        for put in shader.GetInputs():
            sources = put.GetConnectedSources()[0]
            entry[put.GetBaseName()] = ((str(sources[0].source.GetPrim().GetName()), str(sources[0].sourceName))
                                        if sources else plain(put.Get()))
        found[str(child.GetName())] = entry
    return found


# ------------------------------------------------------------------------------------------------ the brief's tests

def test_intake_flips_directx_normals(isolated):
    normal = images(7)["nor"]
    items = write_source_set("rust_coarse_01", 1, convention="dx", normal=normal)
    items += write_source_set("rusty_metal_05", 2, convention="gl", normal=normal)
    write_downloads(items)
    dx = M.intake(source_folder("rust_coarse_01"), "rebar", "rust_coarse_01", True)
    gl = M.intake(source_folder("rusty_metal_05"), "rebar", "rusty_metal_05", False)
    source = decoded(jpg(normal))              # the normal map's pixels as both sources hold them
    out_dx, out_gl = (png_rgba(r["maps"]["normal"]["path"]) for r in (dx, gl))
    assert np.array_equal(out_gl[..., :3], source)                     # OpenGL: as it is
    assert np.array_equal(out_dx[..., 0], source[..., 0]) and np.array_equal(out_dx[..., 2], source[..., 2])
    assert np.array_equal(out_dx[..., 1], 255 - source[..., 1])        # DirectX: green flipped, -y as +y
    assert np.all(out_dx[..., 3] == 255) and np.all(out_gl[..., 3] == 255)
    assert (dx["normal"]["source_convention"], dx["normal"]["green_flipped"]) == ("directx", True)
    assert (gl["normal"]["source_convention"], gl["normal"]["green_flipped"]) == ("opengl", False)
    assert dx["maps"]["normal"]["convention"] == gl["maps"]["normal"]["convention"] == "opengl"
    assert dx["sources"]["normal"]["path"].endswith("rust_coarse_01_nor_dx_2k.jpg")
    assert gl["sources"]["normal"]["path"].endswith("rusty_metal_05_nor_gl_2k.jpg")
    # directx_normal is a bool; a DirectX set taken in as OpenGL finds no OpenGL normal map
    with pytest.raises(TypeError):
        M.intake(source_folder("rust_coarse_01"), "rebar", "rust_coarse_01", 1)


def test_intake_writes_three_maps(isolated):
    items = write_source_set("concrete_wall_009", 11)
    write_downloads(items)
    sources = {item["name"]: item for item in items}
    before = tree(source_folder("concrete_wall_009"))
    record = M.intake(source_folder("concrete_wall_009"), "concrete", "concrete_wall_009", False)
    out = intake_folder("concrete_wall_009")
    assert sorted(os.listdir(out)) == ["colour.png", "normal.png", "packed.png", "set.json"]
    assert tree(source_folder("concrete_wall_009")) == before          # nothing written beside the downloads
    raw = {part: read(os.path.join(source_folder("concrete_wall_009"), f"concrete_wall_009_{part}_2k.jpg"))
           for part in ("diff", "rough", "nor_gl")}
    colour, packed, normal = (png_rgba(os.path.join(out, f"{kind}.png")) for kind in ("colour", "packed", "normal"))
    assert np.array_equal(colour[..., :3], decoded(raw["diff"])) and np.all(colour[..., 3] == 255)
    rough = decoded(raw["rough"], grey=True)
    assert np.array_equal(packed[..., 0], rough)                       # red: roughness
    assert np.all(packed[..., 1] == 0) and np.all(packed[..., 2] == 0) and np.all(packed[..., 3] == 0)
    assert np.array_equal(normal[..., :3], decoded(raw["nor_gl"])) and np.all(normal[..., 3] == 255)
    # the record: family, tile in metres, the three maps with their colour spaces and sha256, the sources
    assert (record["format"], record["name"], record["family"], record["tile_m"]) == (
        "m5-texture-set/1", "concrete_wall_009", "concrete", 1.805)
    for kind, space in (("colour", "sRGB"), ("packed", "raw"), ("normal", "raw")):
        entry = record["maps"][kind]
        path = os.path.join(out, f"{kind}.png")
        assert entry["path"] == P.posix(path) and entry["sha256"] == file_sha(path), kind
        assert entry["bytes"] == os.path.getsize(path) and entry["colour_space"] == space, kind
        assert (entry["width"], entry["height"]) == (32, 32), kind
    assert record["metallic"] == 0.0
    # the roughness: min, mean and max of the decoded map / 255 and its 99th percentile (numpy's linear rule) / 255
    assert record["roughness"] == {"min": int(rough.min()) / 255, "mean": float(rough.mean(dtype=np.float64)) / 255,
                                   "max": int(rough.max()) / 255, "p99": float(np.percentile(rough, 99)) / 255}
    for role, part in (("colour", "diff"), ("roughness", "rough"), ("normal", "nor_gl")):
        item = sources[f"concrete_wall_009_{part}_2k.jpg"]
        assert record["sources"][role] == {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"],
                                           "url": item["url"]}, role
    assert record["licence"] == LICENCE
    asset = record["asset"]                    # m5_assets.record of the three maps
    assert (asset["kind"], asset["name"], asset["licence"]) == ("textures", "concrete_wall_009_intake", LICENCE)
    assert asset["source_url"] == f"{URL}/concrete_wall_009/"
    assert {label: entry["sha256"] for label, entry in asset["files"].items()} == {
        kind: record["maps"][kind]["sha256"] for kind in ("colour", "packed", "normal")}
    data = read(os.path.join(out, "set.json"))
    assert b"\r" not in data and json.loads(data) == record
    # never over a file: a second intake stops with the rename instruction and changes nothing
    made = tree(out)
    with pytest.raises(FileExistsError, match="rename"):
        M.intake(source_folder("concrete_wall_009"), "concrete", "concrete_wall_009", False)
    assert tree(out) == made


def test_choice_is_seeded_and_in_range(sets):
    by_family, m3 = sets["by_family"], synthetic_m3()
    first = M.choose(seeds(1300802063), by_family, m3=m3)
    assert M.choose(seeds(1300802063), copy.deepcopy(by_family), m3=copy.deepcopy(m3)) == first    # the same seeds,
    assert tuple(first) == KEYS and P.json_bytes(first)                                            # the same choice
    # only the scene (geometry) seed drives the choice
    assert M.choose({**seeds(1300802063), "plywood": 5, "clutter": 6}, by_family, m3=m3) == first
    picked = {key: set() for key in KEYS}
    brightness, scales = {"m3": [], "sets": []}, {name: [] for name in [*SETS, "m3", "m3_film"]}
    differ = 0
    for geometry in range(400):
        choice = M.choose(seeds(geometry), by_family, m3=m3)
        differ += choice != first
        for key in KEYS:
            entry = choice[key]
            name = entry["set"]["name"]
            picked[key].add(name)
            m, s = entry["multiplier"], entry["roughness_scale"]
            assert len(m) == 3 and all(isinstance(v, float) and v > 0 for v in m)
            if name == "m3":                   # M3's own material of the key, with the same tint and roughness variety
                assert entry["set"] == m3[key]
            else:
                assert entry["set"] == sets["records"][name] and SETS[name][0] == FAMILY[key]
            luminance, t = luminance_and_hue(m)
            assert 0.85 - 1e-12 <= luminance <= 1.15 + 1e-12, (key, m)
            assert abs(t) <= 0.04 + 1e-12 and abs(m[1] * 2 - (m[0] + m[2])) <= 1e-12
            # the scale within the range, and the 99th percentile of the set's roughness times it at most 1
            assert 0.85 <= s <= 1.15 and s * entry["set"]["roughness"]["p99"] <= 1.0 + 1e-12, (key, s)
            brightness["m3" if name == "m3" else "sets"].append(luminance)
            scales["m3_film" if (key, name) == ("film", "m3") else name].append(s)
    assert differ > 300
    for key in KEYS:                           # M3's material and each set of the family; the film M3's alone
        assert picked[key] == ({"m3"} if key == "film" else
                               {"m3"} | {name for name, (fam, _) in SETS.items() if fam == FAMILY[key]}), key
    for group in brightness.values():
        assert min(group) < 0.87 and max(group) > 1.13
    # M3's scale spans the range in film, whose rendered 99th percentile roughness at the scale 1 lies below 1, and
    # stops at 1 in the other keys, whose rendered 99th percentile lies above 1: the user's decision of 13 Dec 2026
    # (option B); before it, M3's scale spanned the range in every key
    assert min(scales["m3_film"]) < 0.87 and max(scales["m3_film"]) > 1.13
    assert min(scales["m3"]) < 0.87 and 0.99 < max(scales["m3"]) <= 1.0
    assert sets["records"]["dirt"]["roughness"]["p99"] == 1.0          # a roughness map at 1 everywhere
    assert max(scales["dirt"]) <= 1.0 and min(scales["dirt"]) < 0.87
    assert max(scales["concrete_wall_009"]) > 1.0
    # the families must all hold a set, and M3's records name every key
    with pytest.raises(ValueError, match="rebar"):
        M.choose(seeds(1), {f: v for f, v in by_family.items() if f != "rebar"}, m3=m3)
    with pytest.raises(ValueError, match="tie"):
        M.choose(seeds(1), by_family, m3={key: record for key, record in m3.items() if key != "tie"})


def test_cap_uses_the_99th_percentile(sets, isolated):
    assert M.ROUGHNESS_CAP_PERCENTILE == 99
    # concrete_layers' roughness is 0.5 but for one block of 1.0 (0.39 % of its texels): intake records its 99th
    # percentile beside its largest texel
    record = sets["records"]["concrete_layers"]
    rough = decoded(read(record["sources"]["roughness"]["path"]), grey=True)
    p99 = float(np.percentile(rough, 99)) / 255
    assert record["roughness"]["p99"] == p99 and record["roughness"]["max"] == int(rough.max()) / 255
    assert p99 < 0.52 and record["roughness"]["max"] > 0.98
    # the scale's top is 1 over the 99th percentile, not over the largest texel: concrete_layers' scales pass
    # 1 / its largest roughness up to the range's top (its few roughest texels then read above 1, which the renderer
    # clamps), dirt's (1 everywhere) stop at 1 and the synthetic M3 slab's (0.95 at its roughest level) at 1 / 0.95.
    # The slab's dirt levels render here at their stored map's roughness (packed red scale 1, at most 0.95 at the scale
    # 1): since the user's decision of 13 Dec 2026 M3's material stops at 1 where it renders its
    # 99th percentile above 1 (test_m3_scale_at_most_1_where_its_rendered_p99_exceeds_1)
    m3 = synthetic_m3(packed={name: 1.0 for name in M3_MATERIALS["slab"]})
    scales = {"concrete_layers": [], "dirt": [], "m3_slab": []}
    for geometry in range(2000):
        choice = M.choose(seeds(geometry), sets["by_family"], m3=m3)
        for key in KEYS:
            entry = choice[key]
            assert entry["roughness_scale"] * entry["set"]["roughness"]["p99"] <= 1.0 + 1e-12, key
            name = "m3_slab" if (key, entry["set"]["name"]) == ("slab", "m3") else entry["set"]["name"]
            if name in scales:
                scales[name].append(entry["roughness_scale"])
    assert 1.14 < max(scales["concrete_layers"]) <= 1.15
    assert max(scales["concrete_layers"]) * record["roughness"]["max"] > 1.0
    assert 0.99 < max(scales["dirt"]) <= 1.0
    assert 1 / 0.95 - 0.003 < max(scales["m3_slab"]) <= 1 / 0.95 + 1e-12
    # a record of an earlier intake, without its 99th percentile, gets it from its packed map when it is loaded, the
    # file left as it is; a packed map whose bytes are not the recorded ones stops it
    write_downloads(write_source_set("gravel_ground_01", 31, rough=block_roughness(), size=128))
    taken = M.intake(source_folder("gravel_ground_01"), "soil", "gravel_ground_01", False)
    older = copy.deepcopy(taken)
    del older["roughness"]["p99"]
    path = os.path.join(intake_folder("gravel_ground_01"), "set.json")
    os.replace(path, path + ".x")
    with open(path, "wb") as f:
        f.write(M5P.record_bytes(older))
    before = read(path)
    (loaded,) = M.load_sets()["soil"]
    assert loaded == taken and read(path) == before
    with open(taken["maps"]["packed"]["path"], "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="packed.png"):
        M.load_sets()


def test_film_key_keeps_m3s_film(sets, tmp_path):
    # the film key draws M3's film material alone, with the tint and roughness variety of the other candidates; the
    # raw key keeps M3's raw material and the plywood family's sets. Film renders its 99th percentile roughness below
    # 1 at the scale 1 (0.8 x 0.79 here, 0.61 in M3's base), so its scale keeps the range's top under the user's
    # decision of 13 Dec 2026
    m3 = synthetic_m3()
    film, raw = [], set()
    for geometry in range(400):
        choice = M.choose(seeds(geometry), sets["by_family"], m3=m3)
        entry = choice["film"]
        assert entry["set"] == m3["film"]
        luminance, t = luminance_and_hue(entry["multiplier"])
        assert 0.85 - 1e-12 <= luminance <= 1.15 + 1e-12 and abs(t) <= 0.04 + 1e-12
        assert 0.85 <= entry["roughness_scale"] <= 1.15
        film.append((luminance, t, entry["roughness_scale"]))
        raw.add(choice["raw"]["set"]["name"])
    lums, hues, rough = zip(*film)
    assert min(lums) < 0.87 and max(lums) > 1.13 and min(hues) < -0.035 and max(hues) > 0.035
    assert min(rough) < 0.87 and max(rough) > 1.13
    assert raw == {"m3", "oriented_strand_board", "plywood"}
    # a choice whose film takes a downloaded plywood set is refused before anything is written
    choice = M.choose(seeds(1), sets["by_family"], m3=m3)
    choice["film"] = {**choice["film"], "set": sets["records"]["plywood"]}
    out = tmp_path / "material.usda"
    with pytest.raises(ValueError, match="film"):
        M.write_layer(str(out), None, choice)
    with pytest.raises(ValueError, match="film"):
        M.expect(None, choice)
    assert not out.exists()


def test_m3_scale_at_most_1_where_its_rendered_p99_exceeds_1(sets, tmp_path):
    # the user's decision of 13 Dec 2026 (Task 22's option B): M3's material renders its stored
    # roughness map times its packed red scale; where the 99th percentile of that product at the scale 1 lies above 1,
    # its roughness scale is drawn at most 1, so that the variety clamps no texel that M3's own material leaves
    # unclamped. Here every key but film renders above 1 (0.8 x 1.5), the slab through one dirt level alone (0.85 x
    # 1.25; its others 0.9 and 0.95 at the packed scale 1), where the cap of 1 over the slab's 99th percentile would
    # be 1 / 0.95
    m3 = synthetic_m3(packed={"slab_dirt_0": 1.0, "slab_dirt_1": 1.0, "slab_dirt_2": 1.25})
    scales = {key: [] for key in KEYS}
    for geometry in range(1500):
        choice = M.choose(seeds(geometry), sets["by_family"], m3=m3)
        for key in KEYS:
            if choice[key]["set"]["name"] == "m3":
                scales[key].append(choice[key]["roughness_scale"])
    for key in KEYS:
        if key == "film":                      # film renders 0.8 x 0.79 at the scale 1
            assert min(scales[key]) < 0.87 and max(scales[key]) > 1.13
        else:
            assert min(scales[key]) < 0.87 and 0.99 < max(scales[key]) <= 1.0, (key, max(scales[key]))
    # write_layer and expect refuse a scale above 1 for such an M3 material before anything is written, also where
    # the scale times the stored map's 99th percentile stays below 1 (1.05 x 0.8; the slab's 1.05 x 0.95)
    choice = M.choose(seeds(1), sets["by_family"], m3=m3)
    out = tmp_path / "material.usda"
    for key in ("concrete", "slab", "bar"):
        steep = copy.deepcopy(choice)
        steep[key] = {**steep[key], "set": copy.deepcopy(m3[key]), "roughness_scale": 1.05}
        assert 1.05 * steep[key]["set"]["roughness"]["p99"] < 1.0
        with pytest.raises(ValueError, match=f"{key}: .*at most 1"):
            M.write_layer(str(out), None, steep)
        with pytest.raises(ValueError, match=f"{key}: .*at most 1"):
            M.expect(None, steep)
    assert not out.exists()


def test_film_and_sets_keep_the_p99_cap(sets):
    # the user's decision of 13 Dec 2026: film's M3 material, which renders its 99th percentile
    # roughness below 1 at the scale 1 (0.9 x 0.79 here; 0.61 in M3's base), and the texture sets keep the cap of 1
    # over their 99th percentile. So film stops at 1 / 0.9, not at 1, while M3's raw material of the same family,
    # rendering 0.8 x 1.5, stops at 1; a set whose 99th percentile is 0.9 stops at 1 / 0.9, dirt (1 everywhere) at 1
    # and concrete_layers (about 0.5) at the range's top
    m3 = synthetic_m3(p99={"film": 0.9})
    by_family = copy.deepcopy(sets["by_family"])
    (plywood,) = [record for record in by_family["plywood"] if record["name"] == "plywood"]
    plywood["roughness"]["p99"] = 0.9
    scales = {"film": [], "raw_m3": [], "plywood": [], "dirt": [], "concrete_layers": []}
    for geometry in range(1500):
        choice = M.choose(seeds(geometry), by_family, m3=m3)
        for key in KEYS:
            name = choice[key]["set"]["name"]
            label = key if key == "film" else "raw_m3" if (key, name) == ("raw", "m3") else name
            if label in scales:
                scales[label].append(choice[key]["roughness_scale"])
    assert 1 / 0.9 - 0.003 < max(scales["film"]) <= 1 / 0.9 + 1e-12
    assert 1 / 0.9 - 0.003 < max(scales["plywood"]) <= 1 / 0.9 + 1e-12
    assert 0.99 < max(scales["raw_m3"]) <= 1.0
    assert 0.99 < max(scales["dirt"]) <= 1.0
    assert 1.14 < max(scales["concrete_layers"]) <= 1.15


@needs_built("c040_d02")
def test_m3_material_takes_the_variety(sets, plan_draws, m3, tmp_path):
    built = built_of(plan_draws, "c040_d02")
    stage = Usd.Stage.Open(built["inset"]["usd"])
    pbr = json.loads(read(built["base"]["content"]["pbr"]["path"]))
    # m3_sets reads M3's own material of each key from the base scene: the materials that the built stage binds, with
    # their maps, tile, packed scale, ior and non-visual names, and the 99th percentile of each packed map's red
    assert tuple(m3) == KEYS
    for key, record in m3.items():
        assert (record["format"], record["name"], record["family"], record["key"]) == (
            "m5-m3-material/1", "m3", FAMILY[key], key)
        assert tuple(record["materials"]) == M3_MATERIALS[key]
        assert record["base"] == {"manifest": P.posix(BASE), "manifest_sha256": file_sha(BASE)}
        for name, entry in record["materials"].items():
            own = graph(stage, f"/World/Looks/{name}")
            assert entry["pbr"] == pbr["realistic"][name]
            assert entry["wear"] == ({"slab_dirt_0": "v0", "slab_dirt_2": "v2"}.get(name, "v1"))
            assert {kind: entry["maps"][kind]["path"] for kind in KINDS} == {
                kind: own[shader]["file"] for kind, shader in zip(KINDS, ("Colour", "Packed", "Normal"))}
            assert all(entry["maps"][kind]["sha256"] == file_sha(entry["maps"][kind]["path"]) for kind in KINDS)
            assert own["Packed"]["scale"] == pytest.approx(tuple(entry["packed_scale"]), rel=1e-6)
            assert own["Transform"]["scale"] == pytest.approx((1 / entry["tile_m"],) * 2, rel=1e-6)
            assert own["Surface"]["ior"] == pytest.approx(entry["ior"])
            assert [own["material"][f"omni:simready:nonvisual:{f}"] for f in ("base", "coating", "attributes")] == [
                entry["nonvisual"][0], entry["nonvisual"][1], list(entry["nonvisual"][2]) or ["none"]]
            red = png_rgba(entry["maps"]["packed"]["path"])[..., 0]
            assert entry["roughness"] == {"p99": float(np.percentile(red, 99)) / 255}, name
        assert record["roughness"] == {"p99": max(e["roughness"]["p99"] for e in record["materials"].values())}
    # choose reads them itself when none are given
    assert M.choose(seeds(7), sets["by_family"]) == M.choose(seeds(7), sets["by_family"], m3=m3)
    # every key on M3's material, tinted and its roughness scaled: each mesh binds M5's copy of the M3 material that it
    # binds in the built stage (a slab its dirt level's), at MatVar/<key> or, for the slab's dirt levels,
    # MatVar/slab_dirt_<k>
    keys = expected_keys(built)
    dirt = built["site"]["content"]["dirt"]["meshes"]
    source = {path: (dirt[path]["on"].rsplit("/", 1)[1] if key == "slab" else M3_MATERIALS[key][0])
              for path, key in keys.items()}
    for path in keys:                          # the M3 material that each mesh binds in the built stage
        material = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0]
        assert str(material.GetPath()) == f"/World/Looks/{source[path]}", path
    targets ={path: f"{MATERIALS}/{source[path]}" if key == "slab" else f"{MATERIALS}/{key}"
               for path, key in keys.items()}
    # the materials in the keys' order, the slab's dirt levels by name, each with the M3 material that it copies
    defined = {target: next(source[p] for p in keys if targets[p] == target)
               for key in KEYS for target in sorted({targets[p] for p in keys if keys[p] == key})}
    for case, (brightness, hue, scale) in (("varied", (1.1, 0.03, 0.9)), ("untinted", (1.0, 0.0, 1.0))):
        multiplier = tinted(brightness, hue)
        choices = {key: {"set": copy.deepcopy(m3[key]), "multiplier": multiplier, "roughness_scale": scale}
                   for key in KEYS}
        out = tmp_path / f"{case}.usda"
        record = M.write_layer(str(out), built, choices)
        assert layer_bindings(out) == targets
        with_layer = composed(out, built["inset"]["usd"])
        assert [str(p.GetName()) for p in with_layer.GetPrimAtPath(MATERIALS).GetChildren()] == [
            target.rsplit("/", 1)[1] for target in defined]
        for target, name in defined.items():
            # the copy is M3's material, input by input, but for the colour map's scale (the multiplier) and the
            # packed map's red scale (M3's own times the roughness scale)
            got, own = graph(with_layer, target), graph(with_layer, f"/World/Looks/{name}")
            if case == "untinted":
                assert got == own, target
                continue
            assert got["Colour"]["scale"] == pytest.approx((*multiplier, 1.0), rel=1e-6), target
            assert got["Packed"]["scale"] == pytest.approx(
                (own["Packed"]["scale"][0] * scale, *own["Packed"]["scale"][1:]), rel=1e-6), target
            for one in (got, own):
                one["Colour"]["scale"] = one["Packed"]["scale"] = None
            assert got == own, target
        # expect follows: the read-back of the composed stage finds every M5 binding, the stage without the layer not
        want = M.expect(built, choices)
        assert {path: want["bindings"][path] for path in keys} == targets
        assert render_frames.read_back_difference(render_frames.read_back(with_layer, want), want) is None
        assert render_frames.read_back_difference(render_frames.read_back(stage, want), want) is not None
        # the record: every key kept on M3's material, the slabs keep M3's dirt, the maps of M3's materials
        counts = {key: list(keys.values()).count(key) for key in KEYS}
        assert record["kept"] == list(KEYS) and record["bound"] == counts
        assert record["unused"] == [key for key in KEYS if not counts[key]]
        slabs = sorted(path for path, key in keys.items() if key == "slab")
        assert record["dirt_kept"] == slabs and record["dirt_replaced"] == []
        assert sorted(record["refers_to"]) == sorted({m3[keys[path]]["materials"][source[path]]["maps"][kind]["path"]
                                                     for path in keys for kind in KINDS})
        for key in KEYS:
            summary = record["choices"][key]
            assert (summary["set"], summary["roughness_p99"]) == ("m3", m3[key]["roughness"]["p99"])
            assert summary["multiplier"] == multiplier and summary["roughness_scale"] == scale
            assert summary["materials"] == {
                target: {"source": name, "tile_m": m3[key]["materials"][name]["tile_m"],
                         "packed_scale": [m3[key]["materials"][name]["packed_scale"][0] * scale,
                                          *m3[key]["materials"][name]["packed_scale"][1:]],
                         "maps": m3[key]["materials"][name]["maps"]}
                for target, name in defined.items() if targets_key(keys, targets, target) == key}
    # M3's materials read from another base scene are refused before anything is written
    other = {key: {"set": copy.deepcopy(m3[key]), "multiplier": [1.0, 1.0, 1.0], "roughness_scale": 1.0}
             for key in KEYS}
    other["concrete"]["set"]["base"]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="base manifest"):
        M.write_layer(str(tmp_path / "other.usda"), built, other)
    with pytest.raises(ValueError, match="base manifest"):
        M.expect(built, other)
    assert not (tmp_path / "other.usda").exists()


def targets_key(keys, targets, target) -> str:
    """The material key of the meshes that bind target."""
    (key,) = {keys[path] for path, bound in targets.items() if bound == target}
    return key


@needs_built("c040_d02")
def test_m3s_own_materials_follow_the_ruling(sets, plan_draws, m3, tmp_path):
    # M3's base, read only: the 99th percentile of the roughness that each M3 material renders at the scale 1 (its
    # stored packed map's red / 255 times the packed red scale that the built stage's material reads) lies above 1 in
    # every key but film, the premise of the user's decision of 13 Dec 2026
    built = built_of(plan_draws, "c040_d02")
    stage = Usd.Stage.Open(built["inset"]["usd"])
    rendered = {}
    for key in KEYS:
        values = []
        for name in M3_MATERIALS[key]:
            own = graph(stage, f"/World/Looks/{name}")
            red = png_rgba(own["Packed"]["file"])[..., 0]
            values.append(float(np.percentile(red, 99)) / 255 * own["Packed"]["scale"][0])
        rendered[key] = max(values)
    assert [key for key in KEYS if rendered[key] > 1.0] == [key for key in KEYS if key != "film"], rendered
    assert rendered["film"] < 0.7 and min(rendered[key] for key in KEYS if key != "film") > 1.1, rendered
    # so choose draws M3's material at most at 1 in those keys and up to the range's top in film
    scales = {key: [] for key in KEYS}
    for geometry in range(400):
        choice = M.choose(seeds(geometry), sets["by_family"], m3=m3)
        for key in KEYS:
            if choice[key]["set"]["name"] == "m3":
                scales[key].append(choice[key]["roughness_scale"])
    assert min(scales["film"]) < 0.87 and max(scales["film"]) > 1.13
    for key in KEYS:
        if key != "film":
            assert min(scales[key]) < 0.87 and 0.99 < max(scales[key]) <= 1.0, (key, max(scales[key]))
    # write_layer and expect take every key on M3's material at its top (1, film 1.15) and refuse the concrete key at
    # 1.01, whose product with its stored map's 99th percentile (0.85) stays below 1, before anything is written
    tops = {key: 1.15 if key == "film" else 1.0 for key in KEYS}
    choices = {key: {"set": copy.deepcopy(m3[key]), "multiplier": [1.0, 1.0, 1.0], "roughness_scale": tops[key]}
               for key in KEYS}
    record = M.write_layer(str(tmp_path / "top.usda"), built, choices)
    assert {key: record["choices"][key]["roughness_scale"] for key in KEYS} == tops
    assert M.expect(built, choices)["bindings"]
    steep = copy.deepcopy(choices)
    steep["concrete"]["roughness_scale"] = 1.01
    assert 1.01 * m3["concrete"]["roughness"]["p99"] < 1.0
    out = tmp_path / "steep.usda"
    with pytest.raises(ValueError, match="concrete: .*at most 1"):
        M.write_layer(str(out), built, steep)
    with pytest.raises(ValueError, match="concrete: .*at most 1"):
        M.expect(built, steep)
    assert not out.exists()


@pytest.mark.parametrize("draw", [pytest.param(draw, marks=built_marks(draw)) for draw in DRAWS])
def test_layer_binds_whole_meshes_only(sets, plan_draws, m3, tmp_path, draw):
    built = built_of(plan_draws, draw)
    choices = M.choose(find_seeds(sets, new_but_film, m3), sets["by_family"], m3=m3)
    out = tmp_path / "layers" / "material.usda"
    record = M.write_layer(str(out), built, choices)
    data = out.read_bytes()
    assert data.startswith(b"#usda 1.0\n") and b"\r" not in data
    layer = Sdf.Layer.FindOrOpen(str(out))
    assert list(layer.subLayerPaths) == [] and layer.pseudoRoot.ListInfoKeys() == []
    # every binding is an over of a whole mesh of the built stage, to the M5 material of its key (the film's a copy
    # of M3's film material)
    keys = expected_keys(built)
    bindings = layer_bindings(out)
    assert bindings == {path: f"{MATERIALS}/{key}" for path, key in keys.items()}
    stage = Usd.Stage.Open(built["inset"]["usd"])
    for path in bindings:
        prim = stage.GetPrimAtPath(path)
        assert prim.IsValid() and prim.GetTypeName() == "Mesh", path
    # the layer holds no GeomSubset and authors no label or value; its mesh overs hold the binding alone
    specs = []
    layer.Traverse(Sdf.Path.absoluteRootPath, lambda p: specs.append(layer.GetObjectAtPath(p)))
    for spec in specs:
        if isinstance(spec, Sdf.PrimSpec) and not isinstance(spec, Sdf.PseudoRootSpec):
            assert spec.typeName != "GeomSubset" and "apiSchemas" not in spec.ListInfoKeys(), spec.path
            if str(spec.path) in bindings:
                assert spec.specifier == Sdf.SpecifierOver and spec.typeName == "", spec.path
                assert [p.name for p in spec.properties] == ["material:binding"] and not spec.nameChildren, spec.path
            elif not str(spec.path).startswith(MATERIALS):
                assert spec.specifier == Sdf.SpecifierOver and not spec.properties, spec.path
        elif isinstance(spec, (Sdf.AttributeSpec, Sdf.RelationshipSpec)):
            assert not spec.name.startswith(("semantics:", "cmp:")), spec.path
    # composed above the inset stage, every bound mesh binds its M5 material, the read-back finds expect's bindings,
    # and the stage has no GeomSubset
    with_layer = composed(out, built["inset"]["usd"])
    for path, target in bindings.items():
        material = UsdShade.MaterialBindingAPI(with_layer.GetPrimAtPath(path)).ComputeBoundMaterial()[0]
        assert str(material.GetPath()) == target, path
    assert not [p for p in with_layer.Traverse() if p.GetTypeName() == "GeomSubset"]
    want = M.expect(built, choices)
    assert want["looks"] == {"path": "/World/Looks", "set": "look"} and want["look"] == "realistic"
    assert render_frames.read_back_difference(render_frames.read_back(with_layer, want), want) is None
    assert render_frames.read_back_difference(render_frames.read_back(stage, want), want) is not None
    # a material for each key that binds a mesh of the draw, none for the others (unused); the record names the
    # layer, what it bound and the maps it refers to
    counts = {key: list(keys.values()).count(key) for key in KEYS}
    used = [key for key in KEYS if counts[key]]
    assert [str(p.GetName()) for p in with_layer.GetPrimAtPath(MATERIALS).GetChildren()] == used
    assert record["layer"] == {"path": P.posix(out), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    assert record["bound"] == counts and record["kept"] == ["film"]
    assert record["unused"] == [key for key in KEYS if key not in used]
    assert [k for k in KEYS if record["choices"][k]["materials"]] == used
    assert sorted(record["refers_to"]) == sorted(used_maps(choices, used))
    assert record["dirt_kept"] == [] and record["dirt_replaced"] == sorted(p for p, k in keys.items() if k == "slab")
    assert (record["dataset"], record["draw"]) == (DATASET, draw) and P.json_bytes(record)


@needs_built("c040_d02")
def test_digest_unchanged_under_the_layer(sets, plan_draws, m3, tmp_path):
    built = built_of(plan_draws, "c040_d02")
    choices = M.choose(find_seeds(sets, new_but_film, m3), sets["by_family"], m3=m3)
    out = tmp_path / "material.usda"
    M.write_layer(str(out), built, choices)
    inset = built["inset"]["usd"]
    with_layer, without = composed(out, inset), Usd.Stage.Open(inset)
    flat_with, flat_without = tmp_path / "with.usdc", tmp_path / "without.usdc"
    assert with_layer.Export(str(flat_with)) and without.Export(str(flat_without))
    digest = D.digest(str(flat_with))          # the part prims' points, classes, hosts and values
    assert digest == D.digest(str(flat_without)) == D.digest(inset) == built["inset"]["content"]["digest"]
    assert len(digest) == len([p for p in built["inset"]["content"]["path_value"] if p.startswith("/World/Parts/")])
    assert SU.site_digest(str(flat_with)) == built["site"]["content"]["digest"]
    assert labelled(with_layer) == labelled(without)                   # every labelled prim of the stage
    assert len(labelled(with_layer)) == len(m5_stages.path_value(built))


# ------------------------------------------------------------------------------------------------ beyond the brief

def test_constants_and_code_files():
    assert M.FAMILIES == FAMILIES and M.KEYS == KEYS
    assert (M.BRIGHTNESS, M.HUE, M.ROUGHNESS) == ((0.85, 1.15), 0.04, (0.85, 1.15))
    assert M.ROUGHNESS_CAP_PERCENTILE == 99 and M.M3_ONLY == ("film",) and M.M3_MATERIALS == M3_MATERIALS
    assert M.TEXTURE_SETS == SETS and M.MATERIALS_PATH == MATERIALS and M.M3_SET == "m3"
    assert (M.SET_FORMAT, M.LAYER_FORMAT, M.M3_FORMAT) == ("m5-texture-set/1", "m5-material-layer/2",
                                                           "m5-m3-material/1")
    assert M.AUTHOR_VALUES["brightness"] == [0.85, 1.15] and M.AUTHOR_VALUES["hue"] == 0.04
    assert M.AUTHOR_VALUES["roughness"] == [0.85, 1.15] and M.AUTHOR_VALUES["roughness_cap_percentile"] == 99
    assert M.AUTHOR_VALUES["m3_only"] == ["film"]
    # M3's top where its rendered 99th percentile roughness exceeds 1: the user's decision of 13 Dec 2026
    assert M.M3_TOP == 1.0 and M.AUTHOR_VALUES["m3_roughness_top"] == 1.0
    assert M.CODE_FILES[0] == "mat_var.py" and len(M.CODE_FILES) == len(set(M.CODE_FILES))
    assert set(M.CODE_FILES) == import_closure("mat_var.py")
    # M3's material of each key is the base's material of the key's texture set (look.MATERIALS), the slabs' the
    # floor dirt levels that M5's stages lay
    for key in KEYS:
        names = {look.MATERIALS[k].set for k in look.MATERIALS if M.material_key(k) == key}
        assert (("slab_dirt_0", "slab_dirt_1", "slab_dirt_2") if names == {"slab"} else tuple(names)) == \
            M3_MATERIALS[key], key
    assert m5_stages.SETTINGS["dirt"] is True


def test_material_keys():
    want = {"column": "concrete", "wall": "concrete", "kicker": "concrete", "beam": "beam", "stair": "beam",
            "other": "beam", "slab": "slab", "ground": "soil", "film": "film", "raw": "raw", "soldier": "soldier",
            "tie": "tie", "bar": "bar"}
    for key in look.MATERIALS:                 # the coloured steels (clamps, props) have no family
        assert M.material_key(key) == want.get(key), key
    with pytest.raises(ValueError):
        M.material_key("no_such_material")


def test_intake_refuses_what_the_download_record_does_not_hold(isolated):
    items = write_source_set("dirt", 21)
    write_downloads(items[:2])                 # the normal map is not in the record
    with pytest.raises(ValueError, match="dirt_nor_gl_2k.jpg"):
        M.intake(source_folder("dirt"), "soil", "dirt", False)
    changed = copy.deepcopy(items)
    changed[0]["sha256"] = "0" * 64            # the colour map's bytes are not the recorded ones
    write_downloads(changed)
    with pytest.raises(ValueError, match="dirt_diff_2k.jpg"):
        M.intake(source_folder("dirt"), "soil", "dirt", False)
    write_downloads(items)
    with pytest.raises(ValueError, match="family"):                   # dirt is a soil set
        M.intake(source_folder("dirt"), "concrete", "dirt", False)
    with pytest.raises(ValueError, match="tile"):                     # not an approved set: no tile size known
        M.intake(source_folder("dirt"), "soil", "dirt_02", False)
    with pytest.raises(ValueError, match="family"):
        M.intake(source_folder("dirt"), "steel", "dirt", False)
    assert not os.path.exists(M5P.m5_folder("assets", "textures", "intake"))      # nothing written
    M.intake(source_folder("dirt"), "soil", "dirt", False)
    assert sorted(os.listdir(intake_folder("dirt"))) == ["colour.png", "normal.png", "packed.png", "set.json"]


@needs_built("c040_d02")
def test_slab_with_m3_set_keeps_the_dirt(sets, plan_draws, m3, tmp_path):
    built = built_of(plan_draws, "c040_d02")
    choices = M.choose(find_seeds(sets, slab_m3_others_new, m3), sets["by_family"], m3=m3)
    out = tmp_path / "material.usda"
    record = M.write_layer(str(out), built, choices)
    keys = expected_keys(built)
    slabs = sorted(path for path, key in keys.items() if key == "slab")
    dirt = built["site"]["content"]["dirt"]["meshes"]
    levels = {path: dirt[path]["on"].rsplit("/", 1)[1] for path in slabs}    # slab_dirt_<k>: the slab's dirt level
    # each drawn slab binds M5's copy of its dirt level's material, MatVar/slab_dirt_<k>; no MatVar/slab
    bindings = layer_bindings(out)
    assert slabs and bindings == {path: (f"{MATERIALS}/{levels[path]}" if key == "slab" else f"{MATERIALS}/{key}")
                                  for path, key in keys.items()}
    assert record["kept"] == ["slab", "film"] and record["dirt_kept"] == slabs and record["dirt_replaced"] == []
    assert record["bound"]["slab"] == len(slabs)
    assert sorted(record["choices"]["slab"]["materials"]) == sorted({f"{MATERIALS}/{n}" for n in levels.values()})
    want = M.expect(built, choices)
    stage = composed(out, built["inset"]["usd"])
    for path in slabs:                         # the slabs bind their dirt level's copy, which reads M3's dirt maps
        material = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0]
        assert str(material.GetPath()) == f"{MATERIALS}/{levels[path]}" == want["bindings"][path], path
        got, own = graph(stage, f"{MATERIALS}/{levels[path]}"), graph(stage, dirt[path]["on"])
        assert [got[s]["file"] for s in ("Colour", "Packed", "Normal")] == [
            own[s]["file"] for s in ("Colour", "Packed", "Normal")], path
    # the slabs that the stage hides keep M3's dirt binding as M3's read-back wants it
    hidden = {path: entry["on"] for path, entry in dirt.items() if path not in keys}
    assert hidden and {path: want["bindings"][path] for path in hidden} == hidden
    assert render_frames.read_back_difference(render_frames.read_back(stage, want), want) is None
    assert not stage.GetPrimAtPath(f"{MATERIALS}/slab").IsValid()


@needs_built("c040_d02")
def test_material_graph_reads_the_set(sets, plan_draws, m3, tmp_path):
    built = built_of(plan_draws, "c040_d02")
    choices = M.choose(find_seeds(sets, new_but_film, m3), sets["by_family"], m3=m3)
    out = tmp_path / "material.usda"
    M.write_layer(str(out), built, choices)
    stage = composed(out, built["inset"]["usd"])
    for key in (key for key in KEYS if key != "film"):     # the keys on a texture set
        entry, path = choices[key], f"{MATERIALS}/{key}"
        maps = entry["set"]["maps"]
        material = UsdShade.Material(stage.GetPrimAtPath(path))
        surface = material.ComputeSurfaceSource()[0]
        assert surface.GetIdAttr().Get() == "UsdPreviewSurface", key

        def source(name):
            info = surface.GetInput(name).GetConnectedSources()[0][0]
            return UsdShade.Shader(info.source.GetPrim()), info.sourceName
        colour, channel = source("diffuseColor")
        assert channel == "rgb" and colour.GetInput("file").Get().path == maps["colour"]["path"]
        assert colour.GetInput("sourceColorSpace").Get() == "sRGB"
        assert list(colour.GetInput("scale").Get()) == pytest.approx([*entry["multiplier"], 1.0], abs=1e-6)
        packed, channel = source("roughness")
        assert channel == "r" and packed.GetInput("file").Get().path == maps["packed"]["path"]
        assert list(packed.GetInput("scale").Get()) == pytest.approx([entry["roughness_scale"], 1, 1, 1], abs=1e-6)
        metallic, channel = source("metallic")
        assert metallic.GetPath() == packed.GetPath() and channel == "b"
        assert packed.GetInput("sourceColorSpace").Get() == "raw"
        normal, channel = source("normal")
        assert channel == "rgb" and normal.GetInput("file").Get().path == maps["normal"]["path"]
        assert list(normal.GetInput("scale").Get()) == [2, 2, 2, 1] and list(normal.GetInput("bias").Get()) == [
            -1, -1, -1, 0]
        transform = UsdShade.Shader(colour.GetInput("st").GetConnectedSources()[0][0].source.GetPrim())
        assert transform.GetIdAttr().Get() == "UsdTransform2d"
        assert list(transform.GetInput("scale").Get()) == pytest.approx([1 / entry["set"]["tile_m"]] * 2, rel=1e-6)
        for texture in (colour, packed, normal):
            assert texture.GetInput("st").GetConnectedSources()[0][0].source.GetPrim().GetPath() == transform.GetPath()
            assert (texture.GetInput("wrapS").Get(), texture.GetInput("wrapT").Get()) == ("repeat", "repeat")


@needs_built("c040_d02")
def test_write_layer_refusals(sets, plan_draws, m3, tmp_path):
    built = built_of(plan_draws, "c040_d02")
    choices = M.choose(find_seeds(sets, new_but_film, m3), sets["by_family"], m3=m3)
    out = tmp_path / "material.usda"
    with pytest.raises(ValueError, match="usda"):
        M.write_layer(str(tmp_path / "material.usdc"), built, choices)
    missing = {key: entry for key, entry in choices.items() if key != "tie"}
    with pytest.raises(ValueError, match="tie"):
        M.write_layer(str(out), built, missing)
    steep = copy.deepcopy(choices)            # a scale that would read the 99th percentile roughness above 1
    steep["soil"]["set"] = sets["records"]["dirt"]
    steep["soil"]["roughness_scale"] = 1.1
    with pytest.raises(ValueError, match="soil"):
        M.write_layer(str(out), built, steep)
    other = copy.deepcopy(choices)            # a map whose bytes are not the ones the set records
    other["raw"]["set"]["maps"]["colour"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="sha256"):
        M.write_layer(str(out), built, other)
    assert not out.exists()                    # nothing written before every check
    # a scale that reads the largest texel above 1 but the 99th percentile within 1 passes
    lenient = copy.deepcopy(choices)
    lenient["concrete"]["set"] = sets["records"]["concrete_layers"]
    lenient["concrete"]["roughness_scale"] = 1.15
    assert 1.15 * sets["records"]["concrete_layers"]["roughness"]["max"] > 1.0
    assert M.expect(built, lenient)["bindings"]
    M.write_layer(str(out), built, choices)
    before = out.read_bytes()
    with pytest.raises(FileExistsError, match=re.escape(P.rename_text(P.posix(out)))):
        M.write_layer(str(out), built, choices)
    assert out.read_bytes() == before


def test_write_layer_writes_only_in_m5(isolated):
    # a layer path in another milestone's place is refused before anything else is looked at or written
    for path in (os.path.join(P.ISX_OUT, "m3", "layers", "material.usda"),
                 os.path.join(P.OUT_DIR, "m4", "material.usda"), os.path.join(P.ISX_OUT, "material.usda")):
        with pytest.raises(ValueError, match="only under"):
            M.write_layer(path, None, None)
    assert not os.path.exists(P.ISX_OUT) and not os.path.exists(P.OUT_DIR)
    with pytest.raises(ValueError, match="one entry per material key"):                # m5's places pass on
        M.write_layer(os.path.join(M5P.m5_folder("layers", "shared", "c000_d00"), "material.usda"), None, None)
    assert not os.path.exists(P.ISX_OUT)


def test_load_sets_groups_the_intake_records(sets):
    by_family = sets["by_family"]
    assert tuple(by_family) == tuple(FAMILIES)
    for family, records in by_family.items():
        assert [r["name"] for r in records] == sorted(n for n, (f, _) in SETS.items() if f == family)
        assert all(r == sets["records"][r["name"]] for r in records)
