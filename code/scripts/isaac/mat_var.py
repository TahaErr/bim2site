"""Material variety (M5 Tasks 8 and 22, design 5.8 and 5.12): CC0 texture sets and M3's own materials for the
realistic look's materials, per draw and seeded.

Families and keys. FAMILIES gives each family of texture sets the material keys that take one of its sets: concrete
(concrete, beam, slab), soil (soil), plywood (film, raw), timber (soldier) and rebar (tie, bar). A mesh's material key
(material_key) follows its look.MATERIALS key, the key that names its material in the built stage: the key itself
when FAMILIES names it, else its texture set's name when FAMILIES names that set. So columns, walls and kickers take
the concrete key (they bind the base's concrete material), beams, stairs and other elements the beam key, slabs the
slab key, the ground the soil key, panels and decks film or raw (draw_usd.part_material), soldiers, ties and bars
their own keys; the coloured steels of clamps and props take none and keep their materials.

intake(src_dir, family, name, directx_normal) converts one downloaded Poly Haven set (SOURCE_NAMES in src_dir: the
diffuse, roughness and normal JPGs of the 2k version, the normal map nor_gl or, for a DirectX map, nor_dx) into the
pipeline's three maps, written as RGBA PNGs (MAP_NAMES) into the new folder m5_folder("assets", "textures", INTAKE,
name), which is no downloaded set's own folder: colour in sRGB at 8 bits as decoded, alpha 255; packed raw, as M3's
bake packs it (pbr_bake.py), red the roughness, green 0 (clearcoat), blue the family's metallic (METALLIC) and alpha 0
(clearcoat roughness); normal raw in the project's OpenGL convention (+Y, pbr_bake.py), the green channel flipped
(255 - g) for a DirectX map, alpha 255. Only approved downloads are taken in: each source must be the one entry of the
download record (m5_folder("records")/downloads.json, sky_var's record) with its path, kind "textures" and the set's
name as id, with the recorded size and sha256, an https URL and a licence, the three licences equal. name must be one
of TEXTURE_SETS, the ten approved sets with their family and real-world tile in metres (the candidate list's sizes,
from Poly Haven's "dimensions"), so that the tile size is recorded. The set's record set.json is written last: its
format SET_FORMAT, name, family, tile_m, folder, maps ({kind: {"path", "bytes", "sha256", "colour_space", "width",
"height"}}, the packed map with its channels, the normal map with its convention), roughness {"min", "mean", "max",
"p99"} (the packed red channel / 255; "p99" its ROUGHNESS_CAP_PERCENTILE-th percentile, _percentile), metallic,
colour_mean_linear, normal {"source_convention", "green_flipped"}, sources ({role: {"path", "bytes", "sha256",
"url"}}), licence, download_record, asset (m5_assets.record of the three maps, named <name>_intake, with the sources'
common URL folder and their licence), code and versions. intake returns it. load_sets() reads every intake record
back as {family: [records sorted by name]}, the families in FAMILIES' order; a record of an intake made before Task 22,
without "p99", is given it from its packed map, whose bytes must have the recorded sha256 (the file stays as it is).

M3's own material (m3_sets). The material that M5's stages bind to a key's meshes is M3's own material of the key
(M3_MATERIALS): the base scene's realistic material of the key's texture set (look.MATERIALS), and for slabs the floor
dirt levels that M5's stages lay on every slab (m5_stages.SETTINGS; site_usd binds each slab to its level's
material). m3_sets(base_manifest) reads them from M3's base scene manifest (m5_stages.BASE_MANIFEST by default) as the
base defines them: scene_usd._realistic_looks of its textures.json and pbr.json, each read by scene_usd's loader (which
checks every PNG's sha256) and each the file whose sha256 the manifest records. It returns {key: {"format"
(M3_FORMAT), "name" (M3_SET), "family", "key", "materials" ({name: {"pbr" (pbr.json's record key), "wear", "tile_m",
"packed_scale", "ior", "nonvisual", "maps" ({kind: {"path", "sha256"}}), "roughness" {"p99"}}}, in M3_MATERIALS'
order), "roughness" {"p99": the largest of its materials'}, "base" {"manifest", "manifest_sha256"}}}. M3's packed map
holds a roughness pattern in red, which the material's packed scale (pbr.json's, per record and wear) brings to the
material's roughness; "p99" is of the red channel / 255, as for the texture sets. The roughness that M3's material
renders is that red / 255 times its packed red scale, which the renderer clamps at 1, so at the roughness scale 1 its
99th percentile is "p99" times the packed red scale (_rendered_p99, the largest over a key's materials): 1.12 to 1.56
in M3's base for every key but film, whose is 0.61.

choose(draw_seeds, sets_by_family, m3=None) gives each key of KEYS, in that order, {"set", "multiplier",
"roughness_scale"}. A key's candidates are M3's own material (its record of m3, m3_sets() when m3 is None) and the
family's sets of sets_by_family, sorted by name; a key of M3_ONLY (film: no approved plywood set is film-faced) takes
M3's material alone. Every family needs at least one set. A key's stream is
jsnum.mulberry32(seed_for(seed_for(draw_seeds["geometry"], SEED_KEY), key)), the plan's scene seed as sky_var takes
it, and its first four draws give the candidate (index floor(u n)), the brightness b (uniform over BRIGHTNESS), the
hue shift t (uniform in [-HUE, HUE]) and the roughness scale, uniform from ROUGHNESS[0] to the candidate's top (_top):
min(ROUGHNESS[1], 1 / its "p99"), so that the 99th percentile of its roughness times the scale is at most 1 (the
roughest texels above it read more, which the renderer clamps at 1), and for M3's material whose rendered 99th
percentile at the scale 1 (_rendered_p99) lies above 1 at most M3_TOP (1), so that the variety clamps no texel that
M3's own material leaves below 1 (the user's decision of 13 December 2026, Task 22's option B: in
M3's base every key but film; film and the texture sets keep the cap of 1 over their "p99"). The multiplier is
tint(b, t): (1 + t, 1, 1 - t) divided by its BT.709 luminance and times b, so its luminance is b. M3's material takes
them as the texture sets do, within its top.

write_layer(out_path, built, choices) writes a draw's material layer, the new text file out_path (.usda), for the
build built (m5_stages.load_built's) and returns its record. The layer holds no sublayer and no layer metadata: overs
of /World and /World/Looks, the Scope MATERIALS_PATH with a UsdPreviewSurface graph of M5's own per material that
binds at least one mesh of the draw, and an over per mesh whose only opinion is the relationship material:binding to
its material, as M3's floor dirt binds whole slabs (site_usd.py): no GeomSubset, no label, no value, no other
attribute. The meshes are the elements that the stage draws (the inset manifest's hidden bodies left out), the ground
and the parts (the inset manifest's path_value under draw_usd.PARTS_PATH), each a labelled mesh of
m5_stages.path_value(built). A key that binds no mesh of the draw ("unused") gets no material, so that no texture is
loaded for nothing.
- A key whose set is a texture set binds its meshes to MATERIALS_PATH/<key>: Reader, a UsdPrimvarReader_float2 of
  "st"; Transform, a UsdTransform2d of scale 1 / the set's tile, st being in metres; Colour, Packed and Normal,
  UsdUVTextures that repeat, reading the set's maps with sourceColorSpace sRGB, raw and raw and the scales
  (multiplier, 1), (roughness_scale, 1, 1, 1) and scene_usd.NORMAL_SCALE with scene_usd.NORMAL_BIAS; Surface, whose
  diffuseColor reads Colour's rgb, roughness Packed's r, metallic Packed's b and normal Normal's rgb.
- A key whose set is M3's binds each mesh to M5's copy of the M3 material that the mesh binds in the built stage
  (site.json's dirt material for a slab, else draw_usd.material_path of its look.MATERIALS key), one of its record's:
  the material as M3's base defines it (scene_usd.define_pbr with the entry's maps, tile, packed scale, ior and
  non-visual names), with the colour map's scale (multiplier, 1) and the packed map's red scale times roughness_scale.
  The copy lies at MATERIALS_PATH/<key> when the key has one M3 material, and at MATERIALS_PATH/<name> for each of the
  slab's dirt levels, so that slabs keep M3's dirt, tinted and with its roughness scaled (dirt over a new slab set
  would need a new bake, design 5.8).
The record: {"format" (LAYER_FORMAT), "layer" {"path", "sha256", "bytes"}, "dataset", "draw", "seeds", "choices"
({key: {"set" (its name), "family", "multiplier", "roughness_scale", "roughness_p99" (the set's "p99"), "materials"
({material path: {"source" (the set's name or the M3 material's), "tile_m", "packed_scale" (as authored), "maps"
({kind: {"path", "sha256"}})}}, empty for a key that binds no mesh)}}), "bound" ({key: meshes bound}), "kept" (the
keys whose set is M3's), "unused" (the keys that bind no mesh of the draw), "dirt_kept" and "dirt_replaced" (the drawn
slabs that bind a copy of M3's dirt or the new slab material), "refers_to" (m5_assets.check_local of the written
layer: the maps, each local), "values" (AUTHOR_VALUES), "code", "versions"}. Before anything is written it refuses
(ValueError) an out_path that is not an .usda or that lies in paths.ISX_OUT or paths.OUT_DIR outside their m5
folders, choices that are not one valid entry per key (_check_choices), M3 records read from a base manifest other
than the build's, a mesh that is no labelled mesh of the build or whose M3 material its key's record does not name,
and a map of a material it writes whose bytes do not have the recorded sha256; FileExistsError with the rename
instruction when out_path exists.

expect(built, choices) is what the read-back of a colour pass's stage (the material layer over the inset stage) must
find, in render_frames.site_expect's form, which render_frames.read_back and read_back_difference take: site_expect
of the inset manifest's look and site.json (each slab's dirt material), with every mesh that write_layer binds set to
its material there; the slabs that the stage hides keep site_expect's dirt material.

The module reads through paths.check_allowed (paths.read_bytes, paths.read_json, os.listdir, check_local and
scene_usd's loaders) and writes through paths.check_writable (paths.make_folder, paths.write_new); the layer is
exported as text, never saved.
"""
from __future__ import annotations

import copy
import importlib.metadata
import math
import os
import platform
import re

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

import draw_usd
import jsnum
import look
import m5_assets
import m5_paths
import m5_stages
import paths
import render_frames
import scene_usd

# mat_var.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("mat_var.py", "draw_usd.py", "jsnum.py", "look.py", "m5_assets.py", "m5_paths.py", "m5_stages.py",
              "paths.py", "render_frames.py", "scene_usd.py", "parts.py", "scene_pkg.py", "site_usd.py", "states.py",
              "meshes.py", "labels.py", "inset.py", "clutter.py", "figures.py", "pbr.py", "shapes.py",
              "site_extra.py", "site_models.py", "isaac_app.py", "frame_ref.py", "camera.py")

# the M5 plan's author values (docs/superpowers/plans/2026-12-12-isaac-m5.md, Task 8), fixed before any render
FAMILIES = {"concrete": ("concrete", "beam", "slab"), "soil": ("soil",), "plywood": ("film", "raw"),
            "timber": ("soldier",), "rebar": ("tie", "bar")}
BRIGHTNESS = (0.85, 1.15)              # the multiplier's BT.709 luminance, uniform
HUE = 0.04                             # t of the multipliers (1 + t, 1, 1 - t), uniform in [-0.04, 0.04]
ROUGHNESS = (0.85, 1.15)               # the roughness scale, uniform (top held at 1 / the 99th percentile roughness)
# the user's decisions of 13 December 2026 (design 5.12, item 6; plan Task 22)
ROUGHNESS_CAP_PERCENTILE = 99          # the scale's top is 1 over this percentile of the candidate's roughness
M3_ONLY = ("film",)                    # keys whose one candidate is M3's own material (no approved film-faced set)
# the user's decision of 13 December 2026 on Task 22's finding (option B): the top of M3's own
# material's scale where the 99th percentile of the roughness it renders at the scale 1 lies above 1 (_rendered_p99)
M3_TOP = 1.0
AUTHOR_VALUES = {"brightness": list(BRIGHTNESS), "brightness_draw": "uniform", "hue": HUE,
                 "hue_draw": "t uniform in [-hue, hue]; multipliers (1 + t, 1, 1 - t) at unit BT.709 luminance",
                 "roughness": list(ROUGHNESS),
                 "roughness_draw": "uniform up to min(the top, 1 / the candidate's 99th percentile roughness); M3's "
                                   "own material at most m3_roughness_top where the 99th percentile of the roughness "
                                   "it renders at the scale 1 (its stored map's times its packed red scale, the "
                                   "largest of its materials') lies above 1",
                 "roughness_cap_percentile": ROUGHNESS_CAP_PERCENTILE,
                 "m3_roughness_top": M3_TOP,
                 "candidates": "M3's own material and the family's texture sets, equally likely; a key of m3_only "
                               "M3's own material alone",
                 "m3_only": list(M3_ONLY),
                 "m3_variety": "M3's own material takes the same tint and roughness scale: M3's graph with the colour "
                               "map's scale the multiplier and the packed map's red scale times the roughness scale",
                 "source": "author values of the M5 plan (Task 8), fixed before any render; the percentile cap, the "
                           "film key and M3's variety by the user's decisions of 13 December 2026 (design 5.12, "
                           "item 6); M3's top of 1 by the user's decision of 13 December 2026 on Task 22's finding "
                           "(option B); no external source"}
KEYS = tuple(key for keys in FAMILIES.values() for key in keys)               # the material keys, in FAMILIES' order
FAMILY_OF = {key: family for family, keys in FAMILIES.items() for key in keys}
# the ten approved texture sets (.superpowers/sdd/2026-12-12-isaac-m5/task-12-candidates.md, section 2a): family and
# real-world tile in metres, Poly Haven's "dimensions"
TEXTURE_SETS = {"concrete_wall_009": ("concrete", 1.805), "concrete_layers": ("concrete", 1.55),
                "plywood": ("plywood", 0.5), "oriented_strand_board": ("plywood", 2.51),
                "raw_plank_wall": ("timber", 1.87), "raw_wooden_floor_01": ("timber", 2.0),
                "rust_coarse_01": ("rebar", 2.2), "rusty_metal_05": ("rebar", 1.25),
                "gravel_ground_01": ("soil", 3.0), "dirt": ("soil", 2.0)}
# M3's own material of each key in M5's stages (the base's realistic materials, by scene_usd.material_path's names):
# the material of the key's texture set (look.MATERIALS), and for slabs the floor dirt levels that M5's stages lay on
# every slab (m5_stages.SETTINGS["dirt"]; site_usd binds each slab to its level's material)
M3_MATERIALS = {"concrete": ("concrete",), "beam": ("beam",), "slab": scene_usd.DIRT_NAMES, "soil": ("soil",),
                "film": ("film",), "raw": ("raw",), "soldier": ("timber",), "tie": ("rebar",), "bar": ("rebar",)}
# the packed map's metallic per family: 0, as the M3 records of these materials have it (pbr.py: concrete_aged,
# slab_trowelled, soil_dry, plywood_film_brown, plywood_raw, timber_fresh and rust; rust is a dielectric)
METALLIC = {"concrete": 0.0, "soil": 0.0, "plywood": 0.0, "timber": 0.0, "rebar": 0.0}
M3_SET = "m3"                          # the name of M3's own material as a candidate
INTAKE = "intake"                      # m5_folder("assets", "textures", INTAKE, <name>): the converted sets
ASSET_SUFFIX = "_intake"               # the m5_assets record name of a converted set: <name>_intake
SOURCE_NAMES = {"colour": "{name}_diff_2k.jpg", "roughness": "{name}_rough_2k.jpg",
                "normal": "{name}_nor_{convention}_2k.jpg"}                    # Poly Haven's file names
MAP_NAMES = {"colour": "colour.png", "packed": "packed.png", "normal": "normal.png"}
MAP_SPACES = {"colour": "sRGB", "packed": "raw", "normal": "raw"}             # as scene_usd.PBR_KINDS reads them
PACKED_CHANNELS = ["roughness", "clearcoat", "metallic", "clearcoat_roughness"]
SET_RECORD, SET_FORMAT, LAYER_FORMAT = "set.json", "m5-texture-set/1", "m5-material-layer/2"
M3_FORMAT = "m5-m3-material/1"         # m3_sets' records
P_FIELD = f"p{ROUGHNESS_CAP_PERCENTILE}"   # "p99": the percentile's field in a record's roughness
DOWNLOADS = "downloads.json"           # the download record in m5_folder("records")
MATERIALS_PATH = f"{scene_usd.LOOKS_PATH}/MatVar"
LUMA = (0.2126, 0.7152, 0.0722)        # BT.709 luminance weights of linear R, G and B
SEED_KEY = "material"                  # a key's stream: seed_for(seed_for(scene seed, SEED_KEY), key)
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__,
            "usd-core": importlib.metadata.version("usd-core")}


def material_key(look_key: str) -> str | None:
    """The material key (KEYS) of the look.MATERIALS key look_key: look_key itself when FAMILIES names it, else its
    texture set's name when FAMILIES names that set, else None (the coloured steels). ValueError for a key that
    look.MATERIALS does not name."""
    if look_key not in look.MATERIALS:
        raise ValueError(f"no material {look_key!r}; look.MATERIALS names {', '.join(look.MATERIALS)}")
    if look_key in FAMILY_OF:
        return look_key
    texture_set = look.MATERIALS[look_key].set
    return texture_set if texture_set in FAMILY_OF else None


def _percentile(red: np.ndarray) -> float:
    """The ROUGHNESS_CAP_PERCENTILE-th percentile of an 8-bit roughness channel as a roughness from 0 to 1: numpy's
    percentile of its values (linear interpolation), divided by 255."""
    return float(np.percentile(red, ROUGHNESS_CAP_PERCENTILE)) / 255.0


def _packed_p99(data: bytes, shown: str) -> float:
    """The roughness percentile (_percentile) of the red channel of a packed map's PNG bytes, which cv2 decodes as
    stored into blue, green, red and alpha; ValueError naming the file when they are no 8-bit image with four
    channels."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"{shown}: not an 8-bit packed map with four channels that cv2 can decode")
    return _percentile(image[..., 2])


# ------------------------------------------------------------------------------------------------ intake

def _recorded(record_path: str, name: str, sources: dict) -> dict:
    """{role: (the source's bytes, its download record entry)} of the source files of sources ({role: path}), each the
    one entry of the download record record_path with its path, of kind "textures" and id name, whose size and sha256
    its bytes have, with an https URL and a licence; ValueError naming the file otherwise, and when the licences
    differ."""
    listed = paths.read_json(record_path)
    items = listed.get("items") if isinstance(listed, dict) else None
    if not isinstance(items, list):
        raise ValueError(f"{paths.posix(record_path)} is not a download record (it holds no list of items)")
    by_path = {}
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            by_path.setdefault(os.path.normcase(os.path.abspath(item["path"])), []).append(item)
    found = {}
    for role, path in sources.items():
        shown = paths.posix(path)
        matches = by_path.get(os.path.normcase(os.path.abspath(path)), [])
        if len(matches) != 1:
            raise ValueError(f"{shown}: the download record {paths.posix(record_path)} holds {len(matches)} entries "
                             f"for it, not one; intake takes in only the approved downloads that it records")
        item = matches[0]
        if item.get("kind") != "textures" or item.get("id") != name:
            raise ValueError(f"{shown}: the download record lists it as {item.get('kind')!r} of {item.get('id')!r}, "
                             f"not as textures of {name}")
        data = paths.read_bytes(path)
        if paths.sha256(data) != item.get("sha256") or len(data) != item.get("bytes"):
            raise ValueError(f"{shown}: its bytes are not the ones the download record holds (sha256 "
                             f"{item.get('sha256')}, {item.get('bytes')} bytes)")
        url, licence = item.get("url"), item.get("licence")
        if (not isinstance(url, str) or url[:8].lower() != "https://" or len(url) <= 8
                or any(c.isspace() for c in url) or not isinstance(licence, str) or not licence.strip()):
            raise ValueError(f"{shown}: the download record gives it no https URL or no licence")
        found[role] = (data, item)
    if len({item["licence"] for _, item in found.values()}) != 1:
        raise ValueError(f"the sources of {name} carry different licences in the download record")
    return found


def _decode(data: bytes, shown: str, grey: bool) -> np.ndarray:
    """The 8-bit pixels of image bytes as stored (an EXIF orientation is not applied): grey (h, w) or RGB (h, w, 3);
    ValueError naming the file when cv2 cannot decode them."""
    flags = (cv2.IMREAD_GRAYSCALE if grey else cv2.IMREAD_COLOR) | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    if image is None or image.dtype != np.uint8 or image.ndim != (2 if grey else 3):
        raise ValueError(f"{shown}: not an 8-bit image that cv2 can decode")
    return image if grey else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _png(rgba: np.ndarray) -> bytes:
    """The PNG bytes of an RGBA uint8 image whose red, green, blue and alpha hold its channels 0 to 3."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(rgba), cv2.COLOR_RGBA2BGRA))
    if not ok:
        raise RuntimeError("cv2.imencode('.png') failed")
    return buf.tobytes()


def _source_url(urls: list, name: str) -> str:
    """The URL folder that the sources' URLs share, through its last '/'; ValueError unless it is an https URL with a
    host and a path."""
    prefix = os.path.commonprefix(urls)
    folder = prefix[:prefix.rfind("/") + 1]
    host = folder[8:].split("/")[0] if folder[:8].lower() == "https://" else ""
    if not host or folder.count("/") < 4:
        raise ValueError(f"the sources of {name} share no https URL folder ({paths.joined(urls)})")
    return folder


def intake(src_dir, family, name, directx_normal, *, downloads=None) -> dict:
    """Convert the downloaded set name of family, whose files lie in src_dir, into the pipeline's three maps in the
    new folder m5_folder("assets", "textures", INTAKE, name) and return its record (module docstring); downloads is
    the download record (m5_folder("records")/downloads.json by default). Before anything is written: ValueError for a
    family outside FAMILIES, a name that is not one of TEXTURE_SETS or not of family (m5_paths.check_name's refusals
    too), sources that the download record does not hold as they are (_recorded), maps that cv2 cannot decode or that
    differ in size and sources without a common https URL folder; TypeError when directx_normal is not a bool;
    FileExistsError with the rename instruction when the folder exists. The download folder is only read."""
    if family not in FAMILIES:
        raise ValueError(f"{family!r} is not a family of material variety ({paths.joined(list(FAMILIES))})")
    m5_paths.check_name(name)
    m5_paths.check_name(name + ASSET_SUFFIX)   # the asset record's name, checked before anything is written
    if name not in TEXTURE_SETS:
        raise ValueError(f"{name!r} is not one of the approved texture sets, so no tile size is known for it "
                         f"({paths.joined(list(TEXTURE_SETS))})")
    if TEXTURE_SETS[name][0] != family:
        raise ValueError(f"{name} is a set of the family {TEXTURE_SETS[name][0]}, not of the family {family}")
    if not isinstance(directx_normal, bool):
        raise TypeError(f"directx_normal must be a bool, not {directx_normal!r}")
    out = m5_paths.m5_folder("assets", "textures", INTAKE, name)
    if os.path.lexists(paths.check_writable(out)):
        raise FileExistsError(f"{paths.posix(out)} exists; {paths.rename_text(paths.posix(out))}")
    convention = "dx" if directx_normal else "gl"
    folder = os.path.abspath(os.fspath(src_dir))
    sources = {role: os.path.join(folder, pattern.format(name=name, convention=convention))
               for role, pattern in SOURCE_NAMES.items()}
    record_path = os.fspath(downloads) if downloads is not None else os.path.join(m5_paths.m5_folder("records"),
                                                                                    DOWNLOADS)
    found = _recorded(record_path, name, sources)
    colour = _decode(found["colour"][0], paths.posix(sources["colour"]), grey=False)
    rough = _decode(found["roughness"][0], paths.posix(sources["roughness"]), grey=True)
    normal = _decode(found["normal"][0], paths.posix(sources["normal"]), grey=False)
    if not colour.shape[:2] == rough.shape == normal.shape[:2]:
        raise ValueError(f"the maps of {name} differ in size: colour {colour.shape[:2]}, roughness {rough.shape}, "
                         f"normal {normal.shape[:2]}")
    licence = found["colour"][1]["licence"]
    source_url = _source_url([found[role][1]["url"] for role in SOURCE_NAMES], name)
    h, w = rough.shape
    opaque = np.full((h, w, 1), 255, np.uint8)
    zero = np.zeros((h, w), np.uint8)
    metallic = np.full((h, w), int(round(METALLIC[family] * 255)), np.uint8)
    flipped = normal.copy()
    if directx_normal:
        flipped[..., 1] = 255 - normal[..., 1]
    rgba = {"colour": np.concatenate([colour, opaque], axis=-1),
            "packed": np.stack([rough, zero, metallic, zero], axis=-1),
            "normal": np.concatenate([flipped, opaque], axis=-1)}
    encoded = {kind: _png(image) for kind, image in rgba.items()}
    paths.make_folder(out)
    maps = {}
    for kind, data in encoded.items():
        path = os.path.join(out, MAP_NAMES[kind])
        paths.write_new(path, data)
        maps[kind] = {"path": paths.posix(path), "bytes": len(data), "sha256": paths.sha256(data),
                      "colour_space": MAP_SPACES[kind], "width": w, "height": h}
    maps["packed"]["channels"] = list(PACKED_CHANNELS)
    maps["normal"]["convention"] = "opengl"
    asset = m5_assets.record("textures", name + ASSET_SUFFIX, {kind: maps[kind]["path"] for kind in MAP_NAMES},
                             source_url, licence)
    linear = look.srgb_to_linear(colour.astype(np.float64) / 255.0).reshape(-1, 3).mean(axis=0)
    record = {"format": SET_FORMAT, "name": name, "family": family, "tile_m": TEXTURE_SETS[name][1],
              "folder": paths.posix(out), "maps": maps,
              "roughness": {"min": int(rough.min()) / 255, "mean": float(rough.mean(dtype=np.float64)) / 255,
                            "max": int(rough.max()) / 255, P_FIELD: _percentile(rough)},
              "metallic": METALLIC[family], "colour_mean_linear": [float(v) for v in linear],
              "normal": {"source_convention": "directx" if directx_normal else "opengl",
                         "green_flipped": directx_normal},
              "sources": {role: {"path": paths.posix(sources[role]), "bytes": item["bytes"], "sha256": item["sha256"],
                                 "url": item["url"]} for role, (_, item) in found.items()},
              "licence": licence, "download_record": paths.posix(record_path), "asset": asset,
              "code": paths.code_hashes(*CODE_FILES), "versions": _versions()}
    data = m5_paths.record_bytes(record)
    path = os.path.join(out, SET_RECORD)
    paths.write_new(path, data)
    return paths.decode_json(data, paths.posix(path))


def _maps_ok(maps) -> bool:
    """True when maps holds each kind of MAP_NAMES with a path and a sha256."""
    return isinstance(maps, dict) and all(
        isinstance(maps.get(kind), dict) and isinstance(maps[kind].get("path"), str)
        and isinstance(maps[kind].get("sha256"), str) and _SHA256.fullmatch(maps[kind]["sha256"])
        for kind in MAP_NAMES)


def _check_set(record, family, where: str) -> None:
    """ValueError naming where unless record is an intake record (SET_FORMAT) of family (of any family of FAMILIES for
    None): a plain name other than M3_SET, a positive tile, the three maps with a path and a sha256, a largest
    roughness from 0 to 1 and, when it holds one, a 99th percentile roughness from 0 to 1."""
    rough = record.get("roughness") if isinstance(record, dict) else None
    ok = (isinstance(record, dict) and record.get("format") == SET_FORMAT and paths.is_plain(record.get("name"))
          and record.get("name") != M3_SET and record.get("family") in FAMILIES
          and _number(record.get("tile_m")) and record["tile_m"] > 0 and _maps_ok(record.get("maps"))
          and isinstance(rough, dict) and _number(rough.get("max")) and 0.0 <= rough["max"] <= 1.0
          and (P_FIELD not in rough or (_number(rough[P_FIELD]) and 0.0 <= rough[P_FIELD] <= 1.0)))
    if not ok:
        raise ValueError(f"{where}: not a texture set record of intake ({SET_FORMAT})")
    if family is not None and record["family"] != family:
        raise ValueError(f"{where}: {record['name']} is a set of the family {record['family']}, not of {family}")


def _with_p99(record: dict, where: str) -> dict:
    """record when its roughness holds its 99th percentile (P_FIELD), else a copy given it from its packed map
    (_packed_p99), read through paths.read_bytes; ValueError naming where and the file when the map's bytes do not
    have the sha256 that record names."""
    if P_FIELD in record["roughness"]:
        return record
    packed = record["maps"]["packed"]
    data = paths.read_bytes(packed["path"])
    if paths.sha256(data) != packed["sha256"]:
        raise ValueError(f"{where}: {paths.posix(packed['path'])} has the sha256 {paths.sha256(data)}, not the "
                         f"{packed['sha256']} that the record names")
    found = copy.deepcopy(record)
    found["roughness"][P_FIELD] = _packed_p99(data, paths.posix(packed["path"]))
    return found


def load_sets() -> dict:
    """{family: [intake record, ...]} of every set under m5_folder("assets", "textures", INTAKE), the families in
    FAMILIES' order and each family's records sorted by name, read through paths.read_json; a record without its 99th
    percentile roughness (an intake before Task 22) is given it by _with_p99. FileNotFoundError when no set has been
    taken in; ValueError for a folder without its set.json (an unfinished intake), a record that is not an intake
    record of its own name and a packed map whose bytes are not the recorded ones."""
    folder = m5_paths.m5_folder("assets", "textures", INTAKE)
    if not os.path.isdir(paths.check_allowed(folder)):
        raise FileNotFoundError(f"{paths.posix(folder)}: no texture set has been taken in (mat_var.intake)")
    found = {family: [] for family in FAMILIES}
    for name in sorted(os.listdir(paths.check_allowed(folder))):
        shown = paths.posix(os.path.join(folder, name))
        if not os.path.isdir(paths.check_allowed(os.path.join(folder, name))):
            raise ValueError(f"{shown} is not a set folder of intake")
        path = os.path.join(folder, name, SET_RECORD)
        if not os.path.isfile(paths.check_allowed(path)):
            raise ValueError(f"{shown} holds no {SET_RECORD}, an unfinished intake; {paths.rename_text(shown)}")
        record = paths.read_json(path)
        _check_set(record, None, paths.posix(path))
        if record["name"] != name:
            raise ValueError(f"{paths.posix(path)} is the record of {record['name']!r}, not of {name!r}")
        found[record["family"]].append(_with_p99(record, paths.posix(path)))
    return found


# ------------------------------------------------------------------------------------------------ M3's own material

def _m3_looks(base, where: str) -> dict:
    """{M3 material name: entry} of every material that M3_MATERIALS names, as the base manifest base defines it in the
    realistic look (module docstring): scene_usd._realistic_looks of the textures.json and pbr.json that base names,
    each read by scene_usd's loader and each the file whose sha256 base records; each map read through
    paths.read_bytes for its sha256. ValueError naming where for a base without those indexes, an index that is not
    the recorded file and what the loaders refuse."""
    indexes = {}
    for name in ("textures", "pbr"):
        entry = base.get(name) if isinstance(base, dict) else None
        if not (isinstance(entry, dict) and isinstance(entry.get("path"), str)
                and isinstance(entry.get("sha256"), str)):
            raise ValueError(f"{where}: the base manifest names no {name} index with its sha256")
        indexes[name] = entry
    textures = scene_usd.load_textures(indexes["textures"]["path"])
    pbr = scene_usd.load_pbr(indexes["pbr"]["path"])
    for name, loaded in (("textures", textures), ("pbr", pbr)):
        if loaded["sha256"] != indexes[name]["sha256"]:
            raise ValueError(f"{where}: {loaded['path']} is not the {name} index that the base manifest records "
                             f"(sha256 {indexes[name]['sha256']})")
    looks = scene_usd._realistic_looks(textures, pbr)
    found, p99 = {}, {}
    for name in dict.fromkeys(n for names in M3_MATERIALS.values() for n in names):
        record, files, scale = looks[name]
        key = pbr["realistic"][name]
        wear = next((w for w in scene_usd.PBR_WEARS
                     if (pbr["maps"].get((key, w, "colour")) or {}).get("file") == files["colour"]), None)
        if wear is None:
            raise ValueError(f"{where}: no wear level of {key} holds the colour map {files['colour']} of {name}")
        maps = {}
        for kind in MAP_NAMES:
            data = paths.read_bytes(files[kind])
            maps[kind] = {"path": paths.posix(files[kind]), "sha256": paths.sha256(data)}
            if kind == "packed" and maps[kind]["sha256"] not in p99:
                p99[maps[kind]["sha256"]] = _packed_p99(data, maps[kind]["path"])
        base_name, coating, attributes = record["nonvisual"]
        found[name] = {"pbr": key, "wear": wear, "tile_m": float(files["tile_m"]),
                       "packed_scale": [float(v) for v in scale], "ior": float(record["ior"]),
                       "nonvisual": [base_name, coating, list(attributes)], "maps": maps,
                       "roughness": {P_FIELD: p99[maps["packed"]["sha256"]]}}
    return found


def m3_sets(base_manifest=None) -> dict:
    """{key: M3's record of the key} for each key of KEYS (module docstring), read from the base scene manifest
    base_manifest (m5_stages.BASE_MANIFEST by default) through paths.read_bytes; ValueError for what _m3_looks
    refuses."""
    path = os.fspath(base_manifest) if base_manifest is not None else m5_stages.BASE_MANIFEST
    data = paths.read_bytes(path)
    shown = paths.posix(path)
    looks = _m3_looks(paths.decode_json(data, shown), shown)
    found = {}
    for key in KEYS:
        materials = {name: copy.deepcopy(looks[name]) for name in M3_MATERIALS[key]}
        found[key] = {"format": M3_FORMAT, "name": M3_SET, "family": FAMILY_OF[key], "key": key,
                      "materials": materials,
                      "roughness": {P_FIELD: max(entry["roughness"][P_FIELD] for entry in materials.values())},
                      "base": {"manifest": shown, "manifest_sha256": paths.sha256(data)}}
    return found


def _m3_entry_ok(entry) -> bool:
    """True when entry is an M3 material entry of m3_sets' records (module docstring)."""
    if not isinstance(entry, dict):
        return False
    scale, nonvisual, rough = entry.get("packed_scale"), entry.get("nonvisual"), entry.get("roughness")
    return (isinstance(entry.get("pbr"), str) and entry.get("wear") in scene_usd.PBR_WEARS
            and _number(entry.get("tile_m")) and entry["tile_m"] > 0
            and isinstance(scale, list) and len(scale) == 4 and all(_number(v) for v in scale) and scale[0] > 0
            and _number(entry.get("ior")) and entry["ior"] > 0
            and isinstance(nonvisual, list) and len(nonvisual) == 3 and all(isinstance(v, str) for v in nonvisual[:2])
            and isinstance(nonvisual[2], list) and all(isinstance(v, str) for v in nonvisual[2])
            and _maps_ok(entry.get("maps"))
            and isinstance(rough, dict) and _number(rough.get(P_FIELD)) and 0.0 <= rough[P_FIELD] <= 1.0)


def _check_m3(record, key: str, where: str) -> None:
    """ValueError naming where unless record is M3's record of key in m3_sets' form: M3_FORMAT, M3_SET, the key's
    family and the key, the entries of M3_MATERIALS[key] in that order (each with a record key, a wear level, a
    positive tile, four packed scales with a positive red one, a positive ior, the non-visual names, the three maps
    with a path and a sha256 and a 99th percentile roughness from 0 to 1), the largest of their 99th percentiles and a
    base manifest with its sha256."""
    materials = record.get("materials") if isinstance(record, dict) else None
    rough = record.get("roughness") if isinstance(record, dict) else None
    base = record.get("base") if isinstance(record, dict) else None
    ok = (isinstance(record, dict) and record.get("format") == M3_FORMAT and record.get("name") == M3_SET
          and record.get("family") == FAMILY_OF[key] and record.get("key") == key
          and isinstance(materials, dict) and tuple(materials) == tuple(M3_MATERIALS[key])
          and all(_m3_entry_ok(entry) for entry in materials.values())
          and isinstance(rough, dict)
          and rough.get(P_FIELD) == max(entry["roughness"][P_FIELD] for entry in materials.values())
          and isinstance(base, dict) and isinstance(base.get("manifest"), str)
          and isinstance(base.get("manifest_sha256"), str) and _SHA256.fullmatch(base["manifest_sha256"]))
    if not ok:
        raise ValueError(f"{where}: not M3's material record of the key {key} ({M3_FORMAT}, as m3_sets gives it)")


# ------------------------------------------------------------------------------------------------ choosing

def tint(brightness: float, t: float) -> list:
    """The colour multipliers of the brightness and the hue shift t: (1 + t, 1, 1 - t) divided by their BT.709
    luminance and times brightness, so that their luminance is brightness."""
    raw = (1.0 + t, 1.0, 1.0 - t)
    luminance = sum(w * c for w, c in zip(LUMA, raw))
    return [brightness * c / luminance for c in raw]


def _pools(sets_by_family, m3) -> dict:
    """{key: [M3's material of the key, then its family's sets sorted by name]} for each key of KEYS, M3's material
    alone for a key of M3_ONLY; the sets as _with_p99 gives them, M3's records those of m3 (m3_sets() when None, read
    after the sets are checked). ValueError for an unknown family, a family of FAMILIES without a set, a record that
    is not an intake record of its family, a name given twice and M3 records that are not one record per key
    (_check_m3)."""
    if not isinstance(sets_by_family, dict):
        raise ValueError(f"the sets by family must be a dict, not a {type(sets_by_family).__name__}")
    unknown = [family for family in sets_by_family if family not in FAMILIES]
    if unknown:
        raise ValueError(f"no family {paths.joined([repr(f) for f in unknown])}; the families are "
                         f"{paths.joined(list(FAMILIES))}")
    sets = {}
    for family in FAMILIES:
        records = sets_by_family.get(family)
        records = list(records.values()) if isinstance(records, dict) else list(records or [])
        if not records:
            raise ValueError(f"the family {family} holds no texture set; every family needs at least one")
        for record in records:
            _check_set(record, family, f"a set of the family {family}")
        names = [record["name"] for record in records]
        if len(set(names)) != len(names):
            raise ValueError(f"the family {family} names a set twice ({paths.joined(names)})")
        sets[family] = sorted((_with_p99(record, f"the set {record['name']}") for record in records),
                              key=lambda r: r["name"])
    m3 = m3_sets() if m3 is None else m3
    if not isinstance(m3, dict) or set(m3) != set(KEYS):
        given = list(m3) if isinstance(m3, dict) else []
        missing, extra = [k for k in KEYS if k not in given], [k for k in given if k not in KEYS]
        raise ValueError(f"M3's records hold one record per material key; missing "
                         f"{paths.joined(missing or ['none'])}, unknown "
                         f"{paths.joined([repr(k) for k in extra] or ['none'])}")
    for key in KEYS:
        _check_m3(m3[key], key, f"M3's material of {key}")
    return {key: [m3[key]] + ([] if key in M3_ONLY else sets[FAMILY_OF[key]]) for key in KEYS}


def _rendered_p99(record: dict) -> float:
    """The 99th percentile of the roughness that M3's record renders at the roughness scale 1: the largest over its
    materials of the stored map's 99th percentile (P_FIELD, red / 255) times the material's packed red scale, by which
    M3's graph multiplies the packed map's red (the renderer clamps the product at 1). numpy's linear percentile scales
    with a positive factor, so this is the percentile of the product."""
    return max(entry["roughness"][P_FIELD] * float(entry["packed_scale"][0])
               for entry in record["materials"].values())


def _top(record: dict) -> float:
    """The top of the roughness scale of a candidate record (a texture set or M3's record of a key): ROUGHNESS[1], at
    most 1 over its 99th percentile roughness and, for M3's record whose rendered 99th percentile at the scale 1
    (_rendered_p99) lies above 1, at most M3_TOP (module docstring)."""
    p99 = record["roughness"][P_FIELD]
    top = ROUGHNESS[1] if p99 <= 0 else min(ROUGHNESS[1], 1.0 / p99)
    if record["name"] == M3_SET and _rendered_p99(record) > 1.0:
        top = min(top, M3_TOP)
    return top


def choose(draw_seeds: dict, sets_by_family: dict, *, m3=None) -> dict:
    """{key: {"set", "multiplier", "roughness_scale"}} for each key of KEYS, in that order, for a draw whose seeds are
    draw_seeds (the plan's scene_draw.seeds; its "geometry", the scene seed, an int or a str, drives the streams) from
    M3's records m3 (m3_sets' form; m3_sets() when None) and the sets of sets_by_family ({family: a list or dict of
    intake records}), by the rules of the module docstring. Plain JSON; the set records are copies. ValueError for
    seeds without a scene seed and what _pools refuses."""
    scene_seed = draw_seeds.get("geometry") if isinstance(draw_seeds, dict) else None
    if isinstance(scene_seed, bool) or not isinstance(scene_seed, (int, str)):
        raise ValueError(f"the draw seeds must hold the scene seed 'geometry' as an int or a str, not {scene_seed!r}")
    pools = _pools(sets_by_family, m3)
    root = jsnum.seed_for(scene_seed, SEED_KEY)
    choices = {}
    for key in KEYS:
        pool = pools[key]
        rng = jsnum.mulberry32(jsnum.seed_for(root, key))
        u = {name: rng() for name in ("set", "brightness", "hue", "roughness")}
        chosen = copy.deepcopy(pool[min(len(pool) - 1, int(u["set"] * len(pool)))])
        top = _top(chosen)
        brightness = BRIGHTNESS[0] + u["brightness"] * (BRIGHTNESS[1] - BRIGHTNESS[0])
        t = -HUE + 2.0 * HUE * u["hue"]
        choices[key] = {"set": chosen, "multiplier": tint(brightness, t),
                        "roughness_scale": ROUGHNESS[0] + u["roughness"] * (top - ROUGHNESS[0])}
    return choices


def _check_choices(choices) -> None:
    """ValueError naming the key unless choices holds one entry per key of KEYS: a set (M3's record of the key,
    _check_m3, or, for a key outside M3_ONLY, an intake record of its family, _check_set, with its 99th percentile
    roughness), three positive multipliers and a positive roughness scale whose product with the set's 99th percentile
    roughness is at most 1 and which, for M3's record whose rendered 99th percentile at the scale 1 (_rendered_p99)
    lies above 1, is at most M3_TOP."""
    if not isinstance(choices, dict) or set(choices) != set(KEYS):
        given = list(choices) if isinstance(choices, dict) else []
        missing, extra = [k for k in KEYS if k not in given], [k for k in given if k not in KEYS]
        raise ValueError(f"the choices hold one entry per material key; missing {paths.joined(missing or ['none'])}, "
                         f"unknown {paths.joined([repr(k) for k in extra] or ['none'])}")
    for key in KEYS:
        entry, family = choices[key], FAMILY_OF[key]
        if not isinstance(entry, dict) or not {"set", "multiplier", "roughness_scale"} <= set(entry):
            raise ValueError(f"{key}: a choice holds a set, a multiplier and a roughness scale")
        record, m, s = entry["set"], entry["multiplier"], entry["roughness_scale"]
        if not (isinstance(m, (list, tuple)) and len(m) == 3 and all(_number(v) and v > 0 for v in m)):
            raise ValueError(f"{key}: the multiplier {m!r} is not three positive numbers")
        if not (_number(s) and s > 0):
            raise ValueError(f"{key}: the roughness scale {s!r} is not a positive number")
        if isinstance(record, dict) and record.get("name") == M3_SET:
            _check_m3(record, key, f"the set of {key}")
        elif key in M3_ONLY:
            named = record.get("name") if isinstance(record, dict) else record
            raise ValueError(f"{key}: the key takes M3's own material alone (no approved texture set is film-faced), "
                             f"not {named!r}")
        else:
            _check_set(record, family, f"the set of {key}")
            if P_FIELD not in record["roughness"]:
                raise ValueError(f"{key}: the set {record['name']} holds no {P_FIELD} roughness, which choose gives")
        p99 = record["roughness"][P_FIELD]
        if s * p99 > 1.0 + 1e-12:
            raise ValueError(f"{key}: the roughness scale {s} would read the {ROUGHNESS_CAP_PERCENTILE}th percentile "
                             f"roughness {p99:.6g} of {record['name']} as {s * p99:.6g}, above 1")
        if record["name"] == M3_SET and _rendered_p99(record) > 1.0 and s > M3_TOP + 1e-12:
            raise ValueError(f"{key}: M3's material renders its {ROUGHNESS_CAP_PERCENTILE}th percentile roughness at "
                             f"{_rendered_p99(record):.6g} at the scale 1, above 1, so its roughness scale is at most "
                             f"{M3_TOP:g} (the user's decision of 13 December 2026), not {s}")


def _check_base(choices, built) -> None:
    """ValueError naming the key unless each M3 record of choices was read from the base manifest of the build built
    (its path and sha256), whose realistic materials the build's stages bind."""
    base = built["base"]
    for key in KEYS:
        record = choices[key]["set"]
        if record["name"] != M3_SET:
            continue
        named = record["base"]
        if (os.path.normcase(os.path.abspath(named["manifest"])) != os.path.normcase(os.path.abspath(base["path"]))
                or named["manifest_sha256"] != base["sha256"]):
            raise ValueError(f"{key}: M3's material was read from the base manifest {named['manifest']} (sha256 "
                             f"{named['manifest_sha256']}), not from the build's {base['path']} ({base['sha256']})")


# ------------------------------------------------------------------------------------------------ the layer

def _meshes(built) -> dict:
    """{mesh path: (material key, look.MATERIALS key)} of the meshes of the build that the material layer may bind,
    sorted by path: each element of the base manifest that the stage draws (the inset manifest's hidden bodies left
    out) by its role, the ground, and each part of the inset manifest's path_value under draw_usd.PARTS_PATH by
    draw_usd.part_material (host: its value - 1; plywood seed: the plan draw's), those of a family (material_key).
    ValueError for a part whose host is not its holder's id and for a mesh that m5_stages.path_value(built) does not
    hold."""
    base, inset = built["base"]["content"], built["inset"]["content"]
    values = m5_stages.path_value(built)
    hidden = set(inset.get("hidden") or [])
    found = {}
    for element in base["elements"]:
        key = material_key(element["role"])
        if element["id"] not in hidden and key is not None:
            found[element["path"]] = (key, element["role"])
    found[base["ground"]["path"]] = (material_key("ground"), "ground")
    plywood = built["plan_draw"]["scene_draw"]["seeds"]["plywood"]
    prefix = draw_usd.PARTS_PATH + "/"
    for path, value in inset["path_value"].items():
        if not path.startswith(prefix):
            continue
        holder, _, name = path[len(prefix):].partition("/")
        if holder.startswith("E") and int(holder[1:]) != value - 1:
            raise ValueError(f"draw {built['draw']}: the part {path} has the value {value}, not its host's")
        kind = "prop" if holder.startswith("Prop_") else "clamp" if name.startswith("clamp_") else name
        look_key = draw_usd.part_material(name, kind, value - 1, plywood)
        key = material_key(look_key)
        if key is not None:
            found[path] = (key, look_key)
    unknown = sorted(path for path in found if path not in values)
    if unknown:
        raise ValueError(f"draw {built['draw']}: {', '.join(unknown[:5])} are no labelled meshes of the build")
    return dict(sorted(found.items()))


def _targets(built, choices, own: dict) -> dict:
    """{mesh path: (material key, material path, source)} of every mesh that the material layer binds (_meshes), in
    path order: MATERIALS_PATH/<key> and source None for a key on a texture set; for a key on M3's material, source
    the M3 material that the mesh binds in the built stage (own's binding, site_expect's for a slab, else
    draw_usd.material_path of its look.MATERIALS key) and its copy's path (module docstring). ValueError naming the
    mesh when that binding is no material of its key's M3 record."""
    found = {}
    for path, (key, look_key) in _meshes(built).items():
        record = choices[key]["set"]
        if record["name"] != M3_SET:
            found[path] = (key, f"{MATERIALS_PATH}/{key}", None)
            continue
        bound = own.get(path, draw_usd.material_path(look_key))
        name = bound.rsplit("/", 1)[-1]
        if bound != scene_usd.material_path(name) or name not in record["materials"]:
            raise ValueError(f"draw {built['draw']}: {path} binds {bound}, no material of M3's record of the key "
                             f"{key} ({paths.joined(list(record['materials']))})")
        target = f"{MATERIALS_PATH}/{key}" if len(record["materials"]) == 1 else f"{MATERIALS_PATH}/{name}"
        found[path] = (key, target, name)
    return found


def _source(choices, key: str, source) -> dict:
    """The entry whose maps and tile a material of key reads: the key's set for source None, else the entry source
    of its M3 record's materials."""
    record = choices[key]["set"]
    return record if source is None else record["materials"][source]


def _check_maps(entries) -> None:
    """ValueError naming the file unless every map of entries (records and M3 entries, each with its maps), read
    through paths.read_bytes, has the sha256 that its entry records (each file read once)."""
    wanted = {}
    for entry in entries:
        for kind in MAP_NAMES:
            wanted.setdefault(entry["maps"][kind]["path"], set()).add(entry["maps"][kind]["sha256"])
    for path, sha256 in wanted.items():
        data = paths.read_bytes(path)
        if sha256 != {paths.sha256(data)}:
            raise ValueError(f"{paths.posix(path)}: its sha256 is {paths.sha256(data)}, not the one its set records "
                             f"({paths.joined(sorted(sha256))})")


def _texture(stage, path: str, file: str, colour_space: str, st, scale, bias=None):
    """A UsdUVTexture shader at path reading file with sourceColorSpace colour_space, wrapS and wrapT "repeat", st
    connected to st, and the float4 scale and, when given, bias."""
    t = Sdf.ValueTypeNames
    texture = UsdShade.Shader.Define(stage, path)
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", t.Asset).Set(Sdf.AssetPath(file))
    texture.CreateInput("st", t.Float2).ConnectToSource(st)
    for wrap in ("wrapS", "wrapT"):
        texture.CreateInput(wrap, t.Token).Set("repeat")
    texture.CreateInput("sourceColorSpace", t.Token).Set(colour_space)
    texture.CreateInput("scale", t.Float4).Set(Gf.Vec4f(*(float(v) for v in scale)))
    if bias is not None:
        texture.CreateInput("bias", t.Float4).Set(Gf.Vec4f(*(float(v) for v in bias)))
    return texture


def _define(stage, path: str, choice: dict) -> None:
    """The UsdPreviewSurface graph of a key's choice of a texture set at path (module docstring)."""
    t = Sdf.ValueTypeNames
    record = choice["set"]
    maps = record["maps"]
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{path}/Reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", t.String).Set("st")
    transform = UsdShade.Shader.Define(stage, f"{path}/Transform")
    transform.CreateIdAttr("UsdTransform2d")
    transform.CreateInput("in", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
    scale = 1.0 / record["tile_m"]
    transform.CreateInput("scale", t.Float2).Set(Gf.Vec2f(scale, scale))
    st = transform.CreateOutput("result", t.Float2)
    colour = _texture(stage, f"{path}/Colour", maps["colour"]["path"], MAP_SPACES["colour"], st,
                      (*choice["multiplier"], 1.0))
    packed = _texture(stage, f"{path}/Packed", maps["packed"]["path"], MAP_SPACES["packed"], st,
                      (choice["roughness_scale"], 1.0, 1.0, 1.0))
    normal = _texture(stage, f"{path}/Normal", maps["normal"]["path"], MAP_SPACES["normal"], st,
                      scene_usd.NORMAL_SCALE, scene_usd.NORMAL_BIAS)
    surface.CreateInput("diffuseColor", t.Color3f).ConnectToSource(colour.CreateOutput("rgb", t.Float3))
    surface.CreateInput("roughness", t.Float).ConnectToSource(packed.CreateOutput("r", t.Float))
    surface.CreateInput("metallic", t.Float).ConnectToSource(packed.CreateOutput("b", t.Float))
    surface.CreateInput("normal", t.Normal3f).ConnectToSource(normal.CreateOutput("rgb", t.Float3))
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", t.Token))


def _m3_packed(entry: dict, scale) -> list:
    """The packed map's scale of M5's copy of the M3 material entry: the entry's packed scale with its red part (the
    roughness) times scale."""
    packed = [float(v) for v in entry["packed_scale"]]
    packed[0] *= float(scale)
    return packed


def _define_m3(stage, path: str, entry: dict, multiplier, scale) -> None:
    """M5's copy at path of the M3 material entry (module docstring): the material as M3's base defines it,
    scene_usd.define_pbr with the entry's maps, tile, packed scale, ior and non-visual names, but for the colour
    map's scale (multiplier, 1) and the packed map's red scale times scale."""
    maps = {kind: entry["maps"][kind]["path"] for kind in MAP_NAMES}
    maps["tile_m"] = entry["tile_m"]
    scene_usd.define_pbr(stage, path, {"ior": entry["ior"], "nonvisual": entry["nonvisual"]}, maps,
                         tuple(_m3_packed(entry, scale)))
    colour = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Colour"))
    colour.GetInput("scale").Set(Gf.Vec4f(*(float(v) for v in multiplier), 1.0))


def _check_place(out_path: str) -> None:
    """ValueError when out_path lies in paths.ISX_OUT or paths.OUT_DIR outside their m5 folder (M5 writes only there;
    the write guard alone would let M3's and M4's places pass)."""
    form = paths.posix(out_path).lower()
    for top in (paths.ISX_OUT, paths.OUT_DIR):
        root, m5 = paths.posix(top).lower(), paths.posix(os.path.join(top, m5_paths.M5)).lower()
        if form.startswith(root + "/") and not form.startswith(m5 + "/"):
            raise ValueError(f"{paths.posix(out_path)}: M5 writes its layers only under {paths.posix(top)}/"
                             f"{m5_paths.M5}, never in another milestone's place")


def _summary(choices, materials: dict) -> dict:
    """The record's choices (module docstring) for the materials {material path: (key, source)} that the layer
    defines."""
    summary = {}
    for key in KEYS:
        entry = choices[key]
        record, scale = entry["set"], float(entry["roughness_scale"])
        defined = {}
        for path, (owner, source) in materials.items():
            if owner != key:
                continue
            read = _source(choices, key, source)
            defined[path] = {"source": record["name"] if source is None else source, "tile_m": read["tile_m"],
                             "packed_scale": [scale, 1.0, 1.0, 1.0] if source is None else _m3_packed(read, scale),
                             "maps": {kind: {field: read["maps"][kind][field] for field in ("path", "sha256")}
                                      for kind in MAP_NAMES}}
        summary[key] = {"set": record["name"], "family": FAMILY_OF[key],
                        "multiplier": [float(v) for v in entry["multiplier"]], "roughness_scale": scale,
                        "roughness_p99": record["roughness"][P_FIELD], "materials": defined}
    return summary


def write_layer(out_path, built, choices) -> dict:
    """Write the material layer of the build built for choices (choose's) as the new text file out_path (an .usda) and
    return its record (module docstring). Every refusal comes before anything is written."""
    out_path = os.path.abspath(os.fspath(out_path))
    if not out_path.endswith(".usda"):
        raise ValueError(f"{paths.posix(out_path)}: the material layer is written as an .usda")
    _check_place(out_path)
    if os.path.lexists(paths.check_writable(out_path)):
        raise FileExistsError(f"{paths.posix(out_path)} exists; {paths.rename_text(paths.posix(out_path))}")
    _check_choices(choices)
    _check_base(choices, built)
    own = render_frames.site_expect(built["inset"]["content"]["look"], built["site"]["content"])["bindings"]
    targets = _targets(built, choices, own)
    materials = {}                             # {material path: (key, source)}: the keys' order, then by path
    for key in KEYS:
        for path, source in sorted({(target, source) for owner, target, source in targets.values() if owner == key}):
            materials[path] = (key, source)
    _check_maps([_source(choices, key, source) for key, source in materials.values()])
    stage = Usd.Stage.CreateInMemory()         # held while its root layer is exported
    if materials:
        stage.OverridePrim(scene_usd.LOOKS_PATH)
        UsdGeom.Scope.Define(stage, MATERIALS_PATH)
        for path, (key, source) in materials.items():
            if source is None:
                _define(stage, path, choices[key])
            else:
                _define_m3(stage, path, choices[key]["set"]["materials"][source], choices[key]["multiplier"],
                           choices[key]["roughness_scale"])
    bound = {key: 0 for key in KEYS}
    for path, (key, target, _) in targets.items():
        stage.OverridePrim(path).CreateRelationship("material:binding", False).SetTargets([Sdf.Path(target)])
        bound[key] += 1
    layer = stage.GetRootLayer()
    for path in (scene_usd.WORLD_PATH, scene_usd.LOOKS_PATH):    # Scope.Define made them typeless defs; overs here
        spec = layer.GetPrimAtPath(path)
        if spec is not None:
            spec.specifier = Sdf.SpecifierOver
    text = layer.ExportToString().encode("utf-8")
    paths.make_folder(os.path.dirname(out_path))
    paths.write_new(out_path, text)
    slabs = [path for path, (key, _, _) in targets.items() if key == "slab"]
    slab_m3 = choices["slab"]["set"]["name"] == M3_SET
    return {"format": LAYER_FORMAT,
            "layer": {"path": paths.posix(out_path), "sha256": paths.sha256(text), "bytes": len(text)},
            "dataset": built["dataset"], "draw": built["draw"],
            "seeds": copy.deepcopy(built["plan_draw"]["scene_draw"]["seeds"]),
            "choices": _summary(choices, materials), "bound": bound,
            "kept": [key for key in KEYS if choices[key]["set"]["name"] == M3_SET],
            "unused": [key for key in KEYS if not bound[key]],
            "dirt_kept": slabs if slab_m3 else [], "dirt_replaced": [] if slab_m3 else slabs,
            "refers_to": m5_assets.check_local(out_path), "values": copy.deepcopy(AUTHOR_VALUES),
            "code": paths.code_hashes(*CODE_FILES), "versions": _versions()}


def expect(built, choices) -> dict:
    """What the read-back of a colour pass's stage must find (module docstring): render_frames.site_expect's
    {"looks", "look", "visibility", "bindings"} with every mesh that write_layer binds set to its material, the
    bindings sorted by path. ValueError for what _check_choices, _check_base, _targets and _meshes refuse."""
    _check_choices(choices)
    _check_base(choices, built)
    found = render_frames.site_expect(built["inset"]["content"]["look"], built["site"]["content"])
    bindings = dict(found["bindings"])
    for path, (_, target, _) in _targets(built, choices, found["bindings"]).items():
        bindings[path] = target
    return {**found, "bindings": dict(sorted(bindings.items()))}
