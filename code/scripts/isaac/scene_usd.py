"""The scene package as USD for Isaac Sim: scene.usdc with the tie inset, scene_flat.usdc without it, and a manifest.

write_scene_usd writes scene.usdc, scene_flat.usdc and manifest.json (last) into a folder. Both stages hold the same
prims, paths, attributes and labels:
- the stage has metersPerUnit 1, upAxis Z and defaultPrim /World; /World carries cmp:sceneId and cmp:sceneSha256 (the
  sha256 of scene.json);
- /World/Looks, an unlabelled Scope, carries the variant set LOOK_SET with the values LOOKS, and the base selects
  "browser" (M3 Task 11). Every material lies inside a variant, at material_path(<name>), so that no shader input is
  authored outside one: in "browser" one material per texture set of M2 Task 10's textures.json (load_textures), in
  its order, by define_material with look.material(<set>), white and with the set's metalness, as M2 writes it; in
  "realistic" the same paths by define_pbr with the record that pbr.json's realistic table names for the set and its
  family's v1 maps (load_pbr, M3 Task 10's bake), the sets of CLEAN_SETS (whole slabs: the trowelled slab) its v0
  maps. Both looks also hold DIRT_NAMES, the floor dirt's levels that whole slabs take (browser: the slab set's
  network; realistic: the soiled slab with the slab_dirt family's v0, v1 and v2 maps);
- /World/Building/Storey_k is an Xform for each storey index of the elements that get a prim;
- each element with geometry (count > 0) is a Mesh at element_path(el) holding its non-indexed triangles as
  geometry.bin does, with faceVarying normals and st from geometry.bin, the custom cmp:* attributes of its scene.json
  record, the class label labels.class_of_role(role) and the material of its role's texture set in look.MATERIALS
  (app.js materialFor: a column or wall concrete, a beam beam, a slab slab, a stair or other element beam), a slab
  whole, with no GeomSubset (a live rebinding of one left the slabs without labels in Isaac Sim 6.2, M3 Task 13's late
  round); an element with count 0 (a split slab's part) gets no prim;
- /World/Ground is app.js makeGround's soil: a GROUND_SIZE_M square of two triangles (normal +z) at
  min(0, the first storey's floor_top) - GROUND_DROP_M, centred on the plan centre (cx, cy) of the bounds, with the
  label "ground", the material soil, faceVarying st in metres (x - cx + 350, y - cy + 350, makeGround's uv times
  700) and the primvar of look.CALIBRATION["ground"] (apply_ground_setting).
Every mesh is doubleSided, as the browser's label and depth passes draw both sides. The two stages differ only in each
element's points, extent and cmp:insetM: scene.usdc holds inset.inset_element's points cast to float32 and their eps,
scene_flat.usdc geometry.bin's points and 0. Labels come from scene.usdc, depth from scene_flat.usdc (Task 11).

define_material writes a material as M2 Task 13 gives it, the browser's MeshStandardMaterial with its colour,
roughness and normal maps (materials.js): a UsdPreviewSurface (Surface, the metallic workflow) whose diffuseColor reads
the set's colour map through a UsdUVTexture (Colour: sourceColorSpace "sRGB", scale the linear colour multiplier and
1, as three's instance colours multiply the map), whose roughness reads the r channel of the roughness map (Rough:
"raw"), whose normal reads the normal map (Normal: "raw", scale NORMAL_SCALE and bias NORMAL_BIAS, which map its values
from 0 to 1 onto -1 to 1) and whose metallic is the metalness. Each texture repeats and takes st from a
UsdPrimvarReader_float2 of "st" (Reader) through a UsdTransform2d of scale 1 / the set's tile (Transform), since st is
in metres. Nothing under /World/Looks carries a label. draw_usd.py defines its coloured steel materials with it.
load_textures reads textures.json and checks it before anything is written: every texture set that look.MATERIALS
names, the maps of MAPS with MAPS's colour spaces, a positive tile and each PNG's sha256.

apply_class_label authors the multiple-apply schema SemanticsLabelsAPI with the instance name "class" by name and its
token[] attribute semantics:labels:class, which Isaac's semantic annotator reads. usd-core 25.11 and Kit's pxr both
register the schema (UsdSemantics), and the result is what UsdSemantics.LabelsAPI writes.

main() writes the base scene into D:/isaac/out/m3/scene/<scene>/ (or --out; M2's base is in D:/isaac/out/m2/scene)
with the textures of D:/isaac/out/m2/textures/textures.json and the realistic look's maps of D:/isaac/out/m3/pbr/pbr.json,
appends a line to LOG.md and prints a summary:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/scene_usd.py --scene e5127354c1703815 \
        --out D:/isaac/out/m3/scene/e5127354c1703815

M1's base scene in work/out/isaac/scenes/<scene>/ (written by M1's version of this script, without textures) stays as
it is. Outputs are never overwritten: main stops with the instruction to rename an existing folder (paths.rename_text)
before it reads or writes anything, and each file is created new (exclusive create). The folder is made by
paths.make_folder, the USD files are created and exported after paths.check_writable, and the files read (the scene
package, textures.json, pbr.json, the PNG files and the written USD files for their sha256) pass paths.check_allowed.
The manifest records the code hashes of CODE_FILES, so that a stage over this base is stale once any of them changes
(a change of look.CALIBRATION changes look.py); scene_usd takes every record of the realistic look, its mapping and its
packed scales from pbr.json, whose sha256 the manifest records, and imports no pbr module, so CODE_FILES stays M2's.
The Isaac environment imports this module only after start() (smoke_cube.py uses _triangle_mesh and _preview_surface
with CONCRETE), so pxr is then Kit's.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import importlib.metadata
import math
import os
import platform

import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt

import inset
import labels
import look
import paths
import scene_pkg

WORLD_PATH = "/World"
BUILDING_PATH = "/World/Building"
LOOKS_PATH = "/World/Looks"
GROUND_PATH = "/World/Ground"
# M0's smoke scene (smoke_cube.py) authors its boxes with this constant colour (_preview_surface); the base scene's
# materials are textured (define_material)
CONCRETE = ("/World/Looks/Concrete", (0.62, 0.61, 0.58))   # a material's path and diffuse colour
GROUND_SIZE_M = 700.0                          # app.js makeGround: a 700 x 700 m plane, drawn 5 cm lower than
GROUND_DROP_M = 0.05                           # min(0, the first storey's floor_top)
# the ground's two triangles as corner signs (x, y) about its centre, counter-clockwise from above (normal +z), in the
# order of three.js PlaneGeometry(size, size, 1, 1) as makeGround lays it flat
GROUND_CORNERS = ((-1, 1), (-1, -1), (1, 1), (-1, -1), (1, -1), (1, 1))
LABEL_SCHEMA = "SemanticsLabelsAPI:class"      # SemanticsLabelsAPI with the instance name "class"
LABEL_ATTR = "semantics:labels:class"
USD_NAME, FLAT_NAME, MANIFEST_NAME = "scene.usdc", "scene_flat.usdc", "manifest.json"
# scene_usd.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("scene_usd.py", "inset.py", "scene_pkg.py", "labels.py", "look.py", "jsnum.py", "paths.py")
# a texture set's maps (textures.json) and the sourceColorSpace with which its material reads each: the colour map as
# sRGB and the roughness and normal maps raw, as three reads them (SRGBColorSpace and NoColorSpace)
MAPS = {"map": "sRGB", "rough": "raw", "normal": "raw"}
NORMAL_SCALE, NORMAL_BIAS = (2.0, 2.0, 2.0, 1.0), (-1.0, -1.0, -1.0, 0.0)   # the normal map's 0 to 1 as -1 to 1
# M3: the looks, a variant set on LOOKS_PATH whose first value the base selects
LOOKS = ("browser", "realistic")
LOOK_SET = "look"
DIRT_NAMES = ("slab_dirt_0", "slab_dirt_1", "slab_dirt_2")      # the floor dirt levels' materials, for whole slabs
PBR_WEARS = ("v0", "v1", "v2")                 # pbr.json's wear levels; the texture sets take v1, CLEAN_SETS v0
CLEAN_SETS = ("slab",)                         # whole slabs read the clean trowelled slab; the floor dirt is apart
PBR_KINDS = {"colour": "sRGB", "packed": "raw", "normal": "raw"}    # pbr.json's map kinds and colour spaces
NONVISUAL = "omni:simready:nonvisual"          # Isaac Sim's non-visual material attributes (base, coating, attributes)


def apply_class_label(prim, name: str) -> None:
    """Label prim with the class name as Isaac's semantic annotator reads it: the schema SemanticsLabelsAPI:class,
    applied by name, and its token[] attribute semantics:labels:class = [name], not custom, as the schema API authors
    it. ValueError for a name that is not one of labels.CLASSES."""
    if name not in labels.CODE:
        raise ValueError(f"{name!r} is not a class name of labels.CLASSES")
    prim.AddAppliedSchema(LABEL_SCHEMA)
    prim.CreateAttribute(LABEL_ATTR, Sdf.ValueTypeNames.TokenArray, False).Set(Vt.TokenArray([name]))


def class_label(prim) -> list[str]:
    """The class labels of prim (its semantics:labels:class tokens); [] when it has none."""
    attr = prim.GetAttribute(LABEL_ATTR)
    value = attr.Get() if attr else None
    return [] if value is None else [str(token) for token in value]


def apply_ground_setting(prim, setting: str) -> None:
    """Give the ground prim the primvar of the ground setting (look.GROUND_PRIMVARS[setting]: a constant bool primvar
    set true), or none for "as_is". ValueError for a setting that look.GROUND_PRIMVARS does not name."""
    if setting not in look.GROUND_PRIMVARS:
        raise ValueError(f"ground setting {setting!r}: expected one of {', '.join(look.GROUND_PRIMVARS)}")
    name = look.GROUND_PRIMVARS[setting]
    if name is not None:
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar(name, Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)


def element_path(el: scene_pkg.Element) -> str:
    """The prim path of the element's mesh: /World/Building/Storey_{storey}/E{id:04d}."""
    return f"{BUILDING_PATH}/Storey_{el.storey}/E{el.id:04d}"


def material_path(name: str) -> str:
    """The prim path of the material name: LOOKS_PATH/<name>, a texture set's in the base scene and a coloured
    material's in a draw stage."""
    return f"{LOOKS_PATH}/{name}"


def load_textures(path: str) -> dict:
    """Task 10's texture index textures.json at path, read once through paths.read_bytes: {"path" (its absolute path,
    forward slashes), "sha256" (of its bytes), "sets": {set: {"tile_m" (a float, metres), "maps": {map: the absolute
    path, forward slashes, of its PNG beside textures.json}}} in its order, with the maps of MAPS}. The PNG files are
    read for their sha256. ValueError naming the file when it is not valid JSON or holds no list of sets, when a set
    has no positive tile_m, lacks a map of MAPS, gives a map a colour space other than MAPS's or a PNG name that is not
    a file name, when a PNG's bytes do not have its sha256_png, and when a texture set that look.MATERIALS names is
    missing; also (M3) when a set entry is no record with a set name or a set name occurs twice. FileNotFoundError for
    a missing PNG."""
    data = paths.read_bytes(path)
    index = paths.decode_json(data, path)
    if not isinstance(index, dict) or not isinstance(index.get("sets"), list):
        raise ValueError(f"{path}: no list of texture sets")
    folder = paths.posix(os.path.dirname(os.path.abspath(path)))
    sets = {}
    for entry in index["sets"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("set"), str):
            raise ValueError(f"{path}: a texture set entry {entry!r:.60} is not a record with a set name")
        if entry["set"] in sets:
            raise ValueError(f"{path}: the texture set {entry['set']!r} occurs twice")
        name, tile, maps = entry.get("set"), entry.get("tile_m"), entry.get("maps") or {}
        if isinstance(tile, bool) or not isinstance(tile, (int, float)) or not (math.isfinite(tile) and tile > 0):
            raise ValueError(f"{path}: the texture set {name!r} has the tile {tile!r}, not a positive length")
        found = {}
        for kind, space in MAPS.items():
            record = maps.get(kind)
            if not isinstance(record, dict):
                raise ValueError(f"{path}: the texture set {name!r} has no {kind} map")
            if record.get("colour_space") != space:
                raise ValueError(f"{path}: the {kind} map of {name!r} has the colour space "
                                 f"{record.get('colour_space')!r}; its material reads it as {space!r}")
            png = record.get("png")
            if not isinstance(png, str) or png in ("", ".", "..") or os.path.basename(png) != png:
                raise ValueError(f"{path}: the {kind} map of {name!r} names {png!r}, not a file beside textures.json")
            found[kind] = f"{folder}/{png}"
            if paths.sha256(paths.read_bytes(found[kind])) != record.get("sha256_png"):
                raise ValueError(f"{found[kind]}: not the PNG with the sha256 that {path} records")
        sets[name] = {"tile_m": float(tile), "maps": found}
    missing = [name for name in dict.fromkeys(m.set for m in look.MATERIALS.values()) if name not in sets]
    if missing:
        raise ValueError(f"{path}: no texture set {', '.join(missing)}, which look.MATERIALS names")
    return {"path": paths.posix(path), "sha256": paths.sha256(data), "sets": sets}


def define_material(stage: Usd.Stage, path: str, texture_set: dict, material: look.Material) -> UsdShade.Material:
    """Define the material path on stage (module docstring) for the texture set texture_set (a set of
    load_textures': its tile_m and the paths of its maps) with material's metalness and linear colour multiplier, and
    return it."""
    t = Sdf.ValueTypeNames
    result = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{path}/Reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", t.String).Set("st")
    transform = UsdShade.Shader.Define(stage, f"{path}/Transform")
    transform.CreateIdAttr("UsdTransform2d")
    transform.CreateInput("in", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
    scale = 1.0 / texture_set["tile_m"]
    transform.CreateInput("scale", t.Float2).Set(Gf.Vec2f(scale, scale))
    st = transform.CreateOutput("result", t.Float2)
    maps = texture_set["maps"]
    colour = _texture(stage, f"{path}/Colour", maps["map"], MAPS["map"], st, (*material.colour, 1.0))
    rough = _texture(stage, f"{path}/Rough", maps["rough"], MAPS["rough"], st)
    normal = _texture(stage, f"{path}/Normal", maps["normal"], MAPS["normal"], st, NORMAL_SCALE, NORMAL_BIAS)
    surface.CreateInput("diffuseColor", t.Color3f).ConnectToSource(colour.CreateOutput("rgb", t.Float3))
    surface.CreateInput("roughness", t.Float).ConnectToSource(rough.CreateOutput("r", t.Float))
    surface.CreateInput("normal", t.Normal3f).ConnectToSource(normal.CreateOutput("rgb", t.Float3))
    surface.CreateInput("metallic", t.Float).Set(float(material.metalness))
    result.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", t.Token))
    return result


def _texture(stage: Usd.Stage, path: str, file: str, colour_space: str, st, scale=None,
             bias=None) -> UsdShade.Shader:
    """A UsdUVTexture shader at path reading file with sourceColorSpace colour_space, wrapS and wrapT "repeat", its st
    connected to the output st, and scale and bias (float4) when given."""
    t = Sdf.ValueTypeNames
    texture = UsdShade.Shader.Define(stage, path)
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", t.Asset).Set(Sdf.AssetPath(file))
    texture.CreateInput("st", t.Float2).ConnectToSource(st)
    for wrap in ("wrapS", "wrapT"):
        texture.CreateInput(wrap, t.Token).Set("repeat")
    texture.CreateInput("sourceColorSpace", t.Token).Set(colour_space)
    if scale is not None:
        texture.CreateInput("scale", t.Float4).Set(Gf.Vec4f(*scale))
    if bias is not None:
        texture.CreateInput("bias", t.Float4).Set(Gf.Vec4f(*bias))
    return texture


def load_pbr(path: str) -> dict:
    """Task 10's index of the realistic look, pbr.json at path, read once through paths.read_bytes and checked as
    load_textures checks textures.json: {"path" (forward slashes), "sha256" (of its bytes), "maps": {(name, wear,
    kind): {"file" (the absolute path, forward slashes, of its PNG beside pbr.json), "tile_m"}}, "records",
    "realistic", "scales", "code"}. Each PNG is read for its sha256. ValueError naming the file when it is not valid
    JSON, holds no list of sets or no records, realistic, scales or code table, when a set entry is no record or
    names its map twice (name, wear and kind), has a wear level other than PBR_WEARS, a kind other than PBR_KINDS, a
    colour space other than its kind's, a tile that is not positive or a PNG name that is not a file name, when a
    PNG's bytes do not have its sha256_png, and when its code hashes are not today's files' (paths.code_hashes of the
    names it lists), so that a base never pairs maps baked from older records with today's values; FileNotFoundError
    for a missing PNG."""
    data = paths.read_bytes(path)
    index = paths.decode_json(data, path)
    if not isinstance(index, dict) or not isinstance(index.get("sets"), list):
        raise ValueError(f"{path}: no list of map sets")
    for field in ("records", "realistic", "scales", "code"):
        if not isinstance(index.get(field), dict) or not index[field]:
            raise ValueError(f"{path}: no {field} table")
    names = list(index["code"])
    if any(not isinstance(name, str) or os.path.basename(name) != name or not name.endswith(".py") for name in names):
        raise ValueError(f"{path}: its code table names {names}, not module files")
    try:
        today = paths.code_hashes(*names)
    except FileNotFoundError as e:
        raise ValueError(f"{path}: its code table names a module that is gone ({e.filename})") from e
    stale = [name for name in names if today[name] != index["code"][name]]
    if stale:
        raise ValueError(f"{path}: baked by code other than today's {', '.join(stale)}; bake it again")
    folder = paths.posix(os.path.dirname(os.path.abspath(path)))
    maps = {}
    for entry in index["sets"]:
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: a set entry {entry!r:.60} is not a record")
        key = (entry.get("name"), entry.get("wear"), entry.get("kind"))
        if not isinstance(key[0], str) or key[1] not in PBR_WEARS or key[2] not in PBR_KINDS:
            raise ValueError(f"{path}: the set entry {key} has no name, no wear level of {PBR_WEARS} or no kind of "
                             f"{tuple(PBR_KINDS)}")
        if key in maps:
            raise ValueError(f"{path}: the map {key} occurs twice")
        tile = entry.get("tile_m")
        if isinstance(tile, bool) or not isinstance(tile, (int, float)) or not (math.isfinite(tile) and tile > 0):
            raise ValueError(f"{path}: the map {key} has the tile {tile!r}, not a positive length")
        if entry.get("colour_space") != PBR_KINDS[key[2]]:
            raise ValueError(f"{path}: the map {key} has the colour space {entry.get('colour_space')!r}; its material "
                             f"reads it as {PBR_KINDS[key[2]]!r}")
        png = entry.get("png")
        if not isinstance(png, str) or png in ("", ".", "..") or os.path.basename(png) != png:
            raise ValueError(f"{path}: the map {key} names {png!r}, not a file beside pbr.json")
        file = f"{folder}/{png}"
        if paths.sha256(paths.read_bytes(file)) != entry.get("sha256_png"):
            raise ValueError(f"{file}: not the PNG with the sha256 that {path} records")
        maps[key] = {"file": file, "tile_m": float(tile)}
    return {"path": paths.posix(path), "sha256": paths.sha256(data), "maps": maps, "records": index["records"],
            "realistic": index["realistic"], "scales": index["scales"], "code": index["code"]}


def _realistic_looks(textures: dict, pbr: dict) -> dict:
    """{material name: (record, maps, packed_scale)} of the realistic look: each texture set with the record that
    pbr's realistic names for it and its family's v1 maps (v0 for CLEAN_SETS), and DIRT_NAMES[k] with its record and
    the maps of wear level k. ValueError naming what is missing when pbr lacks a record, a map or a packed scale that
    the base reads."""
    wanted = [(name, "v0" if name in CLEAN_SETS else "v1") for name in textures["sets"]]
    wanted += [(name, PBR_WEARS[k]) for k, name in enumerate(DIRT_NAMES)]
    out = {}
    for name, wear in wanted:
        key = pbr["realistic"].get(name)
        record = pbr["records"].get(key) if isinstance(key, str) else None
        if not isinstance(record, dict):
            raise ValueError(f"{pbr['path']}: no record for the material {name!r}")
        family = record.get("family")
        maps = {}
        for kind, map_name in (("colour", key), ("packed", family), ("normal", family)):
            entry = pbr["maps"].get((map_name, wear, kind))
            if entry is None:
                raise ValueError(f"{pbr['path']}: no {kind} map {map_name!r} at {wear}, which {name!r} reads")
            maps[kind] = entry["file"]
        maps["tile_m"] = pbr["maps"][(key, wear, "colour")]["tile_m"]
        scale = (pbr["scales"].get(key) or {}).get(wear)
        if not (isinstance(scale, list) and len(scale) == 4):
            raise ValueError(f"{pbr['path']}: no packed scale of {key!r} at {wear}")
        out[name] = (record, maps, tuple(float(v) for v in scale))
    return out


def define_flat(stage: Usd.Stage, path: str, colour, roughness: float, metallic: float) -> UsdShade.Material:
    """Define the material path on stage as a UsdPreviewSurface (Surface) with the constant inputs diffuseColor
    colour (linear), roughness and metallic, and return it."""
    t = Sdf.ValueTypeNames
    result = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", t.Color3f).Set(Gf.Vec3f(*(float(c) for c in colour)))
    surface.CreateInput("roughness", t.Float).Set(float(roughness))
    surface.CreateInput("metallic", t.Float).Set(float(metallic))
    result.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", t.Token))
    return result


def define_pbr(stage: Usd.Stage, path: str, record: dict, maps: dict, packed_scale: tuple) -> UsdShade.Material:
    """Define the material path on stage for a record of the realistic look (an entry of pbr.json's records) and
    return it: a UsdPreviewSurface (Surface, the metallic workflow) whose diffuseColor reads the colour PNG maps
    ["colour"] (Colour: sRGB, scale 1), whose roughness, clearcoat, metallic and clearcoatRoughness read the r, g, b
    and a of the packed PNG maps["packed"] (Packed: raw, scale packed_scale) and whose normal reads the normal PNG
    maps["normal"] (Normal: raw, NORMAL_SCALE and NORMAL_BIAS), each through M2's Reader and a Transform of scale 1 /
    maps["tile_m"]; ior the record's; the Material prim carries the record's non-visual base and coating (token) and
    attributes (token[], ["none"] for none) as Isaac Sim authors them; opacity, displacement, emissiveColor and
    occlusion stay unauthored."""
    t = Sdf.ValueTypeNames
    result = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{path}/Reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", t.String).Set("st")
    transform = UsdShade.Shader.Define(stage, f"{path}/Transform")
    transform.CreateIdAttr("UsdTransform2d")
    transform.CreateInput("in", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
    scale = 1.0 / maps["tile_m"]
    transform.CreateInput("scale", t.Float2).Set(Gf.Vec2f(scale, scale))
    st = transform.CreateOutput("result", t.Float2)
    colour = _texture(stage, f"{path}/Colour", maps["colour"], PBR_KINDS["colour"], st, (1.0, 1.0, 1.0, 1.0))
    packed = _texture(stage, f"{path}/Packed", maps["packed"], PBR_KINDS["packed"], st, packed_scale)
    normal = _texture(stage, f"{path}/Normal", maps["normal"], PBR_KINDS["normal"], st, NORMAL_SCALE, NORMAL_BIAS)
    surface.CreateInput("diffuseColor", t.Color3f).ConnectToSource(colour.CreateOutput("rgb", t.Float3))
    for name, channel in (("roughness", "r"), ("clearcoat", "g"), ("metallic", "b"), ("clearcoatRoughness", "a")):
        surface.CreateInput(name, t.Float).ConnectToSource(packed.CreateOutput(channel, t.Float))
    surface.CreateInput("normal", t.Normal3f).ConnectToSource(normal.CreateOutput("rgb", t.Float3))
    surface.CreateInput("ior", t.Float).Set(float(record["ior"]))
    base, coating, attributes = record["nonvisual"]
    prim = result.GetPrim()
    prim.CreateAttribute(f"{NONVISUAL}:base", t.Token, True).Set(base)
    prim.CreateAttribute(f"{NONVISUAL}:coating", t.Token, True).Set(coating)
    prim.CreateAttribute(f"{NONVISUAL}:attributes", t.TokenArray, True).Set(Vt.TokenArray(list(attributes) or ["none"]))
    result.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", t.Token))
    return result


@contextlib.contextmanager
def look_edit(stage: Usd.Stage, scope_path: str, look_value: str):
    """Author inside the look look_value of the variant set LOOK_SET on the prim scope_path: the set and the variant
    are made in the edit target's layer when missing, the selection is set there for the edit (ValueError when a
    stronger layer selects another look) and cleared there on exit, so that only the base (LOOKS[0]) and a flavour's
    root layer hold a selection. ValueError for a value not in LOOKS or a missing prim."""
    if look_value not in LOOKS:
        raise ValueError(f"no look {look_value!r}; the looks are {LOOKS}")
    prim = stage.GetPrimAtPath(scope_path)
    if not prim:
        raise ValueError(f"no prim {scope_path} for the look variants")
    vset = prim.GetVariantSets().AddVariantSet(LOOK_SET)
    vset.AddVariant(look_value)
    vset.SetVariantSelection(look_value)
    try:
        if vset.GetVariantSelection() != look_value:
            raise ValueError(f"{scope_path}: a stronger layer selects the look {vset.GetVariantSelection()!r}")
        with vset.GetVariantEditContext():
            yield
    finally:
        vset.ClearVariantSelection()


def write_scene_usd(pkg: scene_pkg.ScenePackage, out_dir: str, textures_json: str, pbr_json: str) -> dict:
    """Write the package as out_dir/scene.usdc (tie inset), out_dir/scene_flat.usdc (no inset) and, last,
    out_dir/manifest.json, with the browser look's materials from the textures of textures_json (M2 Task 10's
    textures.json) and the realistic look's from pbr_json (M3 Task 10's pbr.json), and return the manifest. out_dir is
    made when missing, by paths.make_folder. Before anything is written: PermissionError when out_dir is not a place
    that paths.check_allowed (the USD files are read back for their sha256) and paths.check_writable accept,
    FileExistsError when one of the three files exists, load_textures' and load_pbr's refusals and a ValueError when
    pbr_json lacks a record, map or scale that the realistic look reads; each file is also created exclusively.

    The manifest is {"scene_id", "scene_sha256" (pkg.sha256: scene.json and geometry.bin), "usd", "usd_sha256",
    "usd_flat", "usd_flat_sha256" (the absolute paths of the two USD files and the sha256 of their bytes),
    "usd_version" (pxr's Usd.GetVersion() as "0.25.11"), "tie_step_m" and "tiers" (labels.TIE_STEP_M and TIE_TIER),
    "elements": one {"id", "path", "role", "class", "storey", "inset_m" (its eps)} per element with a prim, "skipped"
    (the ids of the elements with count 0), "ground": {"path", "z", "centre", "size"}, "path_value": {element path:
    id + 1, ..., GROUND_PATH: 0} (inst.png's values of the prim paths that Isaac's instance annotator reports),
    "counts": {"elements", "triangles" (of the element prims), "by_class" (in class code order), "materials" (the
    material paths under LOOKS_PATH)}, "code" (paths.code_hashes of CODE_FILES), "textures" and "pbr": {"path",
    "sha256"} (textures.json's and pbr.json's), "looks": {"path": LOOKS_PATH, "set": LOOK_SET, "values": LOOKS,
    "default": LOOKS[0]}, "dirt_materials" (the material paths of DIRT_NAMES), "calibration" (look.calibration_record(),
    whose ground setting the ground carries) and "versions" {"python", "numpy", "usd-core"}}; its paths have forward
    slashes."""
    out_dir = os.path.abspath(out_dir)
    usd_path, flat_path, manifest_path = (os.path.join(out_dir, name) for name in (USD_NAME, FLAT_NAME, MANIFEST_NAME))
    for path in (usd_path, flat_path, manifest_path):
        paths.check_allowed(paths.check_writable(path))      # on the strings only: nothing is opened
        if os.path.lexists(path):
            raise FileExistsError(f"{path} exists; outputs are never overwritten")
    textures = load_textures(textures_json)
    pbr = load_pbr(pbr_json)
    realistic = _realistic_looks(textures, pbr)
    calibration = look.calibration_record()
    meshes = [el for el in pkg.elements if el.count]
    ground = _ground(pkg.meta)
    inset_geometry = {el.id: inset.inset_element(pkg, el) for el in meshes}
    flat_geometry = {el.id: (scene_pkg.element_vertices(pkg, el)[:, :3], 0.0) for el in meshes}
    paths.make_folder(out_dir)
    for path, geometry in ((usd_path, inset_geometry), (flat_path, flat_geometry)):
        stage = _stage(pkg, meshes, geometry, ground, textures, realistic, calibration["ground"])   # held, exported
        export_new(stage, path)
    by_class = collections.Counter(labels.class_of_role(el.role) for el in meshes)
    manifest = {
        "scene_id": pkg.scene_id, "scene_sha256": dict(pkg.sha256),
        "usd": paths.posix(usd_path), "usd_sha256": paths.sha256(paths.read_bytes(usd_path)),
        "usd_flat": paths.posix(flat_path), "usd_flat_sha256": paths.sha256(paths.read_bytes(flat_path)),
        "usd_version": ".".join(str(part) for part in Usd.GetVersion()),
        "tie_step_m": labels.TIE_STEP_M, "tiers": dict(labels.TIE_TIER),
        "elements": [{"id": el.id, "path": element_path(el), "role": el.role, "class": labels.class_of_role(el.role),
                      "storey": el.storey, "inset_m": inset_geometry[el.id][1]} for el in meshes],
        "skipped": [el.id for el in pkg.elements if not el.count],
        "ground": ground,
        "path_value": {**{element_path(el): el.id + 1 for el in meshes}, GROUND_PATH: 0},
        "counts": {"elements": len(meshes), "triangles": sum(el.count // 3 for el in meshes),
                   "by_class": {name: by_class[name] for name in labels.CLASSES if by_class[name]},
                   "materials": len(textures["sets"]) + len(DIRT_NAMES)},
        "code": paths.code_hashes(*CODE_FILES),
        "textures": {"path": textures["path"], "sha256": textures["sha256"]},
        "pbr": {"path": pbr["path"], "sha256": pbr["sha256"]},
        "looks": {"path": LOOKS_PATH, "set": LOOK_SET, "values": list(LOOKS), "default": LOOKS[0]},
        "dirt_materials": [material_path(name) for name in DIRT_NAMES],
        "calibration": calibration,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "usd-core": importlib.metadata.version("usd-core")},
    }
    paths.write_new(manifest_path, paths.json_bytes(manifest))
    return manifest


def _ground(meta: dict) -> dict:
    """The manifest's ground record, placed as app.js makeGround places the soil: a GROUND_SIZE_M square at z =
    min(0, storeys[0].floor_top) - GROUND_DROP_M, with 0 in place of floor_top when storeys is empty or its first
    record has no floor_top (app.js line 396), centred on the plan centre of meta["bounds"]."""
    storeys = meta["storeys"]
    floor_top = storeys[0].get("floor_top") if storeys else None
    z = min(0.0, 0.0 if floor_top is None else float(floor_top)) - GROUND_DROP_M
    low, high = meta["bounds"]["min"], meta["bounds"]["max"]
    return {"path": GROUND_PATH, "z": z, "centre": [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2],
            "size": GROUND_SIZE_M}


def _stage(pkg: scene_pkg.ScenePackage, meshes: list, geometry: dict, ground: dict, textures: dict, realistic: dict,
           ground_setting: str) -> Usd.Stage:
    """The scene's stage in memory (module docstring). geometry gives each element's (points, eps) by id: its mesh's
    points and cmp:insetM. ground is _ground's record, textures load_textures', realistic _realistic_looks' and
    ground_setting the ground's setting (look.GROUND_PRIMVARS)."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, WORLD_PATH).GetPrim()
    stage.SetDefaultPrim(world)
    world.CreateAttribute("cmp:sceneId", Sdf.ValueTypeNames.String).Set(pkg.scene_id)
    world.CreateAttribute("cmp:sceneSha256", Sdf.ValueTypeNames.String).Set(pkg.sha256["scene.json"])
    UsdGeom.Scope.Define(stage, LOOKS_PATH)
    materials = _looks(stage, textures, realistic)
    UsdGeom.Xform.Define(stage, BUILDING_PATH)
    for storey in sorted({el.storey for el in meshes}):
        UsdGeom.Xform.Define(stage, f"{BUILDING_PATH}/Storey_{storey}")
    t = Sdf.ValueTypeNames
    for el in meshes:
        rows = scene_pkg.element_vertices(pkg, el)
        points, eps = geometry[el.id]
        label = labels.class_of_role(el.role)
        mesh = _triangle_mesh(stage, element_path(el), points, rows[:, 3:6], materials[look.MATERIALS[el.role].set],
                              label)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", t.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
            Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(rows[:, 6:8])))
        prim = mesh.GetPrim()
        for name, kind, value in (("cmp:id", t.Int, el.id), ("cmp:guid", t.String, el.guid),
                                  ("cmp:ifc", t.String, el.ifc), ("cmp:role", t.Token, el.role),
                                  ("cmp:storey", t.Int, el.storey), ("cmp:z0", t.Double, el.z0),
                                  ("cmp:z1", t.Double, el.z1), ("cmp:insetM", t.Double, eps)):
            prim.CreateAttribute(name, kind).Set(value)
    (cx, cy), half = ground["centre"], ground["size"] / 2
    corners = [(cx + sx * half, cy + sy * half, ground["z"]) for sx, sy in GROUND_CORNERS]
    soil = _triangle_mesh(stage, GROUND_PATH, corners, [(0.0, 0.0, 1.0)] * len(corners),
                          materials[look.MATERIALS["ground"].set], "ground")
    st = np.array([(half + sx * half, half + sy * half) for sx, sy in GROUND_CORNERS], dtype=np.float32)
    UsdGeom.PrimvarsAPI(soil).CreatePrimvar("st", t.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray.FromNumpy(st))
    apply_ground_setting(soil.GetPrim(), ground_setting)
    return stage


def _looks(stage: Usd.Stage, textures: dict, realistic: dict) -> dict:
    """The materials of LOOKS_PATH in the look variants (module docstring), the base selecting LOOKS[0]; returns
    {material name: the composed Material}: each texture set and DIRT_NAMES."""
    names = [*textures["sets"], *DIRT_NAMES]
    for value in LOOKS:
        with look_edit(stage, LOOKS_PATH, value):
            for name in names:
                if value == "realistic":
                    define_pbr(stage, material_path(name), *realistic[name])
                else:
                    set_name = name if name in textures["sets"] else "slab"
                    define_material(stage, material_path(name), textures["sets"][set_name], look.material(set_name))
    stage.GetPrimAtPath(LOOKS_PATH).GetVariantSets().GetVariantSet(LOOK_SET).SetVariantSelection(LOOKS[0])
    return {name: UsdShade.Material(stage.GetPrimAtPath(material_path(name))) for name in names}


def _triangle_mesh(stage: Usd.Stage, path: str, points, normals, material: UsdShade.Material,
                   label: str) -> UsdGeom.Mesh:
    """A Mesh of non-indexed triangles at path, as geometry.bin holds them: points (n, 3) authored as float32,
    faceVertexCounts all 3, faceVertexIndices 0 to n - 1, normals (n, 3) faceVarying, subdivisionScheme none,
    orientation rightHanded, doubleSided true, the extent of the float32 points, the material bound and the class
    label."""
    pts = np.ascontiguousarray(points, dtype=np.float32)
    n = len(pts)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(n // 3, 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(n, dtype=np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([pts.min(axis=0), pts.max(axis=0)])))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    apply_class_label(mesh.GetPrim(), label)
    return mesh


def _preview_surface(stage: Usd.Stage, path: str, rgb: tuple) -> UsdShade.Material:
    """A Material at path whose surface is a UsdPreviewSurface (path/Shader) with diffuseColor rgb and roughness 1:
    M0's smoke scene's material (CONCRETE)."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material


def export_new(stage: Usd.Stage, path: str) -> None:
    """Export stage's root layer as the new file path (its extension picks the format): its folder is made by
    paths.make_folder, the file is created exclusively after paths.check_writable (FileExistsError when it exists),
    then pxr fills it, at the path that passes paths.check_writable again. The caller holds stage: the root layer of
    a released in-memory stage has expired. write_scene_usd and draw_usd.write_draw write their USD files with it."""
    paths.make_folder(os.path.dirname(path))
    with open(paths.check_writable(path), "xb"):
        pass
    if not stage.GetRootLayer().Export(paths.check_writable(path)):
        raise OSError(f"{path}: the USD export failed")


def _summary(manifest: dict) -> str:
    """'N elements, T triangles, ground G, M materials, usd <first 16 of its sha256>, flat <first 16 of its sha256>',
    with G the ground's triangles."""
    counts = manifest["counts"]
    return (f"{counts['elements']} elements, {counts['triangles']} triangles, ground {len(GROUND_CORNERS) // 3}, "
            f"{counts['materials']} materials, usd {manifest['usd_sha256'][:16]}, "
            f"flat {manifest['usd_flat_sha256'][:16]}")


def main(argv: list[str] | None = None) -> None:
    """Write the scene package --scene as the base scene into --out (by default paths.milestone_isx()/scene/<scene>/,
    M3's ISX_OUT/m3/scene/<scene>/), with the browser look's textures of ISX_OUT/m2/textures/textures.json and the
    realistic look's maps of paths.milestone_isx()/pbr/pbr.json (write_scene_usd), append a line to LOG.md with
    paths.log_line and print _summary's line. FileExistsError with the rename instruction when that folder exists,
    checked before anything is read or written."""
    ap = argparse.ArgumentParser(description="Write a scene package as the base scene USD for Isaac Sim: scene.usdc "
                                             "(faces inset by tie tier), scene_flat.usdc (no inset) and manifest.json, "
                                             "with the materials of two looks: the browser's (the texture sets of "
                                             "D:/isaac/out/m2/textures/textures.json) and the realistic one "
                                             "(D:/isaac/out/m3/pbr/pbr.json).")
    ap.add_argument("--scene", required=True, type=lambda text: paths.folder_name(text, "scene"),
                    help="a scene package folder in work/out/cmp728/sim3d/scenes, e.g. e5127354c1703815")
    ap.add_argument("--out", help="the new folder to write (default: D:/isaac/out/m3/scene/<scene>)")
    args = ap.parse_args(argv)
    out_dir = paths.posix(args.out or f"{paths.milestone_isx()}/scene/{args.scene}")
    if os.path.lexists(out_dir):
        raise FileExistsError(paths.rename_text(out_dir))
    manifest = write_scene_usd(scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, args.scene)), out_dir,
                               f"{paths.milestone_isx('m2')}/textures/textures.json",
                               f"{paths.milestone_isx()}/pbr/pbr.json")
    counts, primvar = manifest["counts"], look.GROUND_PRIMVARS[manifest["calibration"]["ground"]]
    paths.log_line(f"The base scene USD (scene_usd.py) of the scene package {args.scene} was written to {out_dir} "
                   f"with {counts['elements']} elements of {counts['triangles']} triangles, a ground of "
                   f"{len(GROUND_CORNERS) // 3} triangles and {counts['materials']} materials in two looks, the "
                   f"browser look from the texture sets of {manifest['textures']['path']} and the realistic look "
                   f"from {manifest['pbr']['path']}, and the ground carried "
                   f"{f'the primvar {primvar}' if primvar else 'no primvar'}. Its record is {out_dir}/{MANIFEST_NAME}; "
                   f"the sha256 of scene.usdc began with {manifest['usd_sha256'][:16]} and that of scene_flat.usdc "
                   f"with {manifest['usd_flat_sha256'][:16]}.")
    print(_summary(manifest))


if __name__ == "__main__":
    main()
