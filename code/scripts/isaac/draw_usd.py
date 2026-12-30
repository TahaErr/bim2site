"""One scene draw of the browser simulator as a USD stage for Isaac Sim: the parts of the draw's construction states
over the base scene, with their materials, in two flavours, the inset one lit by the draw's sun and sky, with a
manifest.

write_draw writes, for a frame record of a draw (the milestone's frames.json, frame_ref.select_draws) in the flavour
"inset" or "flat", out_dir/dome.hdr (inset flavour only), out_dir/stage.usdc and, last, out_dir/manifest.json. The
draw's states are states.effective_for_draw(pkg.elements, n, scene_draw.requested, the storey records' mixed settings,
scene_draw.seeds.geometry), n being the number of storey records, and they must give the record's storey states,
slab_above and floor; the parts are parts.draw_parts of them. The base scene is M3's (scene_usd.write_scene_usd with
the textures of textures.json and the realistic look's pbr.json): its manifest records the code hashes of
scene_usd.CODE_FILES, which must be today's, and both indexes, whose sha256 must still be the files' (site_usd.
base_indexes). M3 Task 12: each draw also has a site layer (site_usd.write_site, its site.json passed as
site_manifest_path), the site content of the draw, which both flavours share; and the stage selects look_value, one of
scene_usd.LOOKS, on /World/Looks. VARIANT_SETTINGS (site_usd's) gives each render variant its look, added kinds and
floor dirt.

The stage's root layer has metersPerUnit 1, upAxis Z and defaultPrim /World, and sublayers, by their absolute paths, the
site layer and then the base scene's USD file: the base manifest's scene.usdc (with the tie inset) in the inset flavour
and its scene_flat.usdc in the flat one. Above them the layer holds
- an over with visibility "invisible" for every element prim of the base whose body the page does not draw
  (states.body_drawn false): a column or wall in any state but concrete and stripping_partial, and a slab, beam,
  stair or other element that does not exist in the draw;
- the coloured materials that its parts use, inside the look variants of /World/Looks: look.MATERIALS[key] at
  /World/Looks/<set>_<key> for each key outside BASE_KEYS (clamp_<k>, outer_<k>, inner, base and head), in the order
  of look.MATERIALS, in "browser" by scene_usd.define_material with the steel set of textures.json as M2 writes them
  and in "realistic" by scene_usd.define_pbr with the record that pbr.json's realistic table names at wear level
  PART_WEAR; and the selection look_value of the look variant set;
- /World/Parts, an Xform, with an Xform /World/Parts/E{id:04d} per host in id order (a column or wall with parts, or a
  slab or beam with ceiling plywood) that holds the Mesh children panel, soldier, clamp_{k} (k a colour index of
  DrawParts.clamp_colour, ascending), tie, bar, kicker and deck that the draw has, in that order, and then an Xform
  /World/Parts/Prop_{i:04d} per prop with the Mesh children outer_{k} (k its colour index), inner, base and head;
- in the inset flavour only, look.author_lights' sun and sky dome for the draw's sun (scene_draw.sun_elevation and
  sun_azimuth), the dome reading dome.hdr beside the stage: look.dome_texture of that sun, written with cv2.imwrite
  after cv2.cvtColor from RGB to BGR, row 0 at the top. The flat flavour serves depth only and holds no light.
A Mesh merges its kind's records in their order (meshes.merge): a column's or wall's boxes by box_mesh, with the uv
rule "merged" for panels and kickers and "instanced" for soldiers, clamps and ties, and its bars by bar_mesh; the deck's
plates by plate_mesh and its boxes by box_mesh ("merged"); a prop's tubes by bar_mesh and its plates by box_mesh
("instanced"), where parts.prop_parts places them. A mesh without triangles is left out. Each Mesh has the points,
faceVertexCounts 3, faceVertexIndices 0 to n - 1, faceVarying normals and primvars:st of its triangles, its extent,
doubleSided, subdivisionScheme none and orientation rightHanded, the class label labels.PART_CLASS[kind], cmp:host (Int:
the host's id, or a prop's instance id len(pkg.elements) + i) and cmp:kind (Token: its kind, "prop" for the four prop
meshes), and is bound to the material of part_material (material_path): a panel or the deck to the base's film or raw
by look.plywood_film(scene_draw.seeds.plywood, host id), a kicker to concrete, a soldier to timber, a tie or bar to
rebar (the base's materials), and a clamp or prop mesh to its coloured steel. The inset flavour writes each column and
wall panel box 2 x labels.PANEL_INSET_M smaller in each size about its centre; every other part, the deck plywood
included, keeps its size, and both flavours hold the same prims. A prim's value in inst.png is its cmp:host + 1: the
host's id + 1, or 935 + i for prop i of the base scene.

digest(stage_path) describes a stage's part prims for comparisons across runs and code versions: for each labelled
prim spec under /World/Parts of the stage's own root layer (its sublayers never composed), in path order, the sha256
of its float32 points, its class, its cmp:host and its value. Materials and lights leave it unchanged. The base scene
and the site layer are covered by the sha256 of their files, which the manifest records.

main() writes every draw of the milestone's frames.json (or those of --draws) as
D:/isaac/out/m3/<variant>/stages/<dataset>/<draw>/: its site layer in site/ (reused when an earlier run wrote it over
the same base) and both flavours (or --flavour) in <flavour>/, from each draw's first frame record, with the settings
of --variant (VARIANT_SETTINGS), over the base scene of --base (by default
D:/isaac/out/m3/scene/e5127354c1703815/manifest.json); the flavours of a draw must hold the same part prims and hidden
bodies (minor 136). It appends a line to LOG.md and prints a line per draw and a summary:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/draw_usd.py --dataset gercekci-v2 --flavour both

Outputs are never overwritten: write_draw stops with the rename instruction (paths.rename_text) when out_dir exists, and
main checks every folder that it would write before it writes one. Files are read through paths.check_allowed and
written through paths.check_writable: dome.hdr by cv2.imwrite into the file created exclusively first, the stage by
scene_usd.export_new (exclusive create) and the manifest by paths.write_new. The module runs in the project environment
(usd-core) only; no Isaac script imports it.
"""
from __future__ import annotations

import argparse
import collections
import importlib.metadata
import json
import os
import platform
import time

import cv2
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

import labels
import look
import meshes
import parts
import paths
import scene_pkg
import scene_usd
import site_usd
import states

FLAVOURS = ("inset", "flat")                   # with the base's tie inset and the panel inset, or without either
PARTS_PATH = "/World/Parts"
STAGE_NAME, MANIFEST_NAME, DOME_NAME = "stage.usdc", "manifest.json", "dome.hdr"
SITE_FOLDER = "site"                           # a draw's site layer folder beside its flavours
# draw_usd.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("draw_usd.py", "states.py", "parts.py", "meshes.py", "jsnum.py", "labels.py", "scene_pkg.py",
              "scene_usd.py", "inset.py", "look.py", "paths.py", "site_usd.py", "clutter.py", "figures.py", "pbr.py",
              "shapes.py", "site_extra.py", "site_models.py")
# M3: the render variants' site settings (site_usd's): the look the stage selects, the added kinds shown, floor dirt
VARIANT_SETTINGS = site_usd.VARIANT_SETTINGS
# minor 219: the look.MATERIALS keys whose material is the base scene's texture set material (white), named once
BASE_KEYS = frozenset(("column", "wall", "beam", "slab", "stair", "other", "ground", "film", "raw", "kicker", "soldier",
                       "tie", "bar"))
PART_WEAR = 1                                  # the wear level of the parts' realistic materials (the base's sets')
# the classes of the parts in class code order: panel, formwork, rebar, prop, kicker
PART_CLASSES = tuple(sorted(set(labels.PART_CLASS.values()), key=labels.CODE.__getitem__))
_BASE_USD = {"inset": "usd", "flat": "usd_flat"}          # the base manifest's key of each flavour's USD file
_BOX_UV = {"panel": "merged", "kicker": "merged", "soldier": "instanced", "clamp": "instanced", "tie": "instanced"}
_HOST_KINDS = ("panel", "soldier", "clamp", "tie", "bar", "kicker", "deck")      # a host's meshes, in this order
# main's LOG.md wording of each flavour's lights
LIGHTS_TEXT = {"inset": "each inset stage held its draw's sun and sky dome, with the dome texture dome.hdr beside it",
               "flat": "the flat stages held no light"}


def write_draw(pkg: scene_pkg.ScenePackage, base_manifest_path: str, draw_record: dict, out_dir: str,
               flavour: str, site_manifest_path: str, look_value: str) -> dict:
    """Write the draw of draw_record (a record of the milestone's frames.json) over the base scene of base_manifest_path
    (a manifest of scene_usd.write_scene_usd for pkg) in flavour (module docstring): out_dir/dome.hdr in the inset
    flavour, out_dir/stage.usdc and, last, out_dir/manifest.json; return the manifest. out_dir and its parents are made
    by paths.make_folder.

    Before anything is written: ValueError for a flavour outside FLAVOURS; FileExistsError with the rename instruction
    when out_dir exists; PermissionError when out_dir is not a place that paths.check_writable and (the files are read
    back) paths.check_allowed accept; ValueError when the base manifest is not of pkg (its scene_sha256), when it is
    not one of M2's (no code hashes or no textures.json), when its code hashes are not today's of
    scene_usd.CODE_FILES, when its textures.json has another sha256 now (or scene_usd.load_textures refuses it), when
    the flavour's base USD file is not the one that the base manifest hashes, when the base lacks a material that the
    parts use, when the record has another number of storey records than the scene has storeys, or when the storey
    records' state, slab_above and floor are not the port's.

    The manifest is {"dataset", "draw" (the record's), "flavour", "base": {"manifest", "manifest_sha256", "usd",
    "usd_sha256"} (the base manifest and the flavour's base USD file, as the stage sublayers it, with the sha256 of
    their bytes), "usd", "usd_sha256" (the stage file), "scene_draw" (the record's), "effective": {"state",
    "slab_above", "floor"} (the port's states of the draw), "hidden" (the ids of the elements given an invisible over,
    in the base's order), "counts": {"by_class" (the part prims per class, in class code order, classes without one
    left out), "prims"}, "path_value" ({part prim path: its value} in the stage's order), "props" ([{i, id, x, y, z0,
    z1}] of DrawParts.props), "digest" (digest of the stage file) and "digest_sha256" (the sha256 of
    paths.json_bytes(digest)), "textures" ({"path", "sha256"} of textures.json, the base's), "dome" ({"path", "sha256"}
    of dome.hdr in the inset flavour, None in the flat one), "calibration" (look.calibration_record()), "code"
    (paths.code_hashes of CODE_FILES), "versions" {"python", "numpy", "cv2", "usd-core"}}. Its paths are absolute, with
    forward slashes."""
    if flavour not in FLAVOURS:
        raise ValueError(f"flavour {flavour!r}: expected one of {FLAVOURS}")
    if look_value not in scene_usd.LOOKS:
        raise ValueError(f"look {look_value!r}: expected one of {scene_usd.LOOKS}")
    stage_path, manifest_path, dome_path = (os.path.join(os.path.abspath(out_dir), name)
                                            for name in (STAGE_NAME, MANIFEST_NAME, DOME_NAME))
    for path in (stage_path, manifest_path, *((dome_path,) if flavour == "inset" else ())):
        paths.check_allowed(paths.check_writable(path))      # on the strings only: nothing is opened (minor 135)
    if os.path.lexists(out_dir):
        raise FileExistsError(paths.rename_text(out_dir))
    raw = paths.read_bytes(base_manifest_path)
    try:
        base = json.loads(raw)
    except ValueError as e:                    # json.JSONDecodeError, UnicodeDecodeError
        raise ValueError(f"{base_manifest_path}: not valid JSON ({e})") from e
    if base.get("scene_sha256") != pkg.sha256:
        raise ValueError(f"{base_manifest_path}: a base scene of another scene package than {pkg.folder}")
    textures, pbr_index = site_usd.base_indexes(base, base_manifest_path)
    site_raw = paths.read_bytes(site_manifest_path)
    site = paths.decode_json(site_raw, site_manifest_path)
    if site.get("base", {}).get("manifest_sha256") != paths.sha256(raw) or site.get("draw") != draw_record["draw"]:
        raise ValueError(f"{site_manifest_path}: not the site layer of draw {draw_record['draw']} over "
                         f"{base_manifest_path}")
    site_usd_path = paths.posix(site["usd"])
    if paths.sha256(paths.read_bytes(site_usd_path)) != site.get("usd_sha256"):
        raise ValueError(f"{site_usd_path} is not the file that {site_manifest_path} hashes")
    base_usd = paths.posix(base[_BASE_USD[flavour]])
    base_usd_sha256 = paths.sha256(paths.read_bytes(base_usd))
    if base_usd_sha256 != base[_BASE_USD[flavour] + "_sha256"]:
        raise ValueError(f"{base_usd} is not the file that {base_manifest_path} hashes")
    eff = _effective(pkg, draw_record)
    drawn = parts.draw_parts(pkg, eff)
    hidden = [e for e in base["elements"] if not states.body_drawn(pkg.elements[e["id"]], eff)]
    part_meshes = _part_meshes(drawn, inset=flavour == "inset")
    plywood = draw_record["scene_draw"]["seeds"]["plywood"]
    keys = [part_material(path.rsplit("/", 1)[1], kind, host, plywood) for path, kind, host, _ in part_meshes]
    stage = _stage(base_usd, site_usd_path, [e["path"] for e in hidden], part_meshes, keys, textures, pbr_index,
                   look_value)                 # held while exported
    dome = None
    if flavour == "inset":
        sun = draw_record["scene_draw"]["sun_elevation"], draw_record["scene_draw"]["sun_azimuth"]
        look.author_lights(stage, *sun, paths.posix(dome_path))
        paths.make_folder(os.path.dirname(dome_path))
        dome = _write_dome(dome_path, *sun)
    scene_usd.export_new(stage, stage_path)
    found = digest(stage_path)
    by_class = collections.Counter(labels.PART_CLASS[kind] for _, kind, _, _ in part_meshes)
    manifest = {
        "dataset": draw_record["dataset"], "draw": draw_record["draw"], "flavour": flavour, "look": look_value,
        "base": {"manifest": paths.posix(base_manifest_path), "manifest_sha256": paths.sha256(raw),
                 "usd": base_usd, "usd_sha256": base_usd_sha256},
        "site": {"manifest": paths.posix(os.path.abspath(site_manifest_path)),
                 "manifest_sha256": paths.sha256(site_raw), "usd": site_usd_path, "usd_sha256": site["usd_sha256"]},
        "usd": paths.posix(stage_path), "usd_sha256": paths.sha256(paths.read_bytes(stage_path)),
        "scene_draw": draw_record["scene_draw"],
        "effective": {"state": eff.state, "slab_above": eff.slab_above, "floor": eff.floor},
        "hidden": [e["id"] for e in hidden],
        "deck_hosts": {str(host): pkg.elements[host].role for host in sorted(drawn.deck)},
        "counts": {"by_class": {name: by_class[name] for name in labels.CLASSES if by_class[name]},
                   "prims": len(part_meshes)},
        "path_value": {**{path: _value(host) for path, _, host, _ in part_meshes}, **site["path_value"]},
        "props": [prop._asdict() for prop in drawn.props],
        "digest": found, "digest_sha256": paths.sha256(paths.json_bytes(found)),
        "textures": {"path": textures["path"], "sha256": textures["sha256"]},
        "dome": dome,
        "calibration": look.calibration_record(),
        "code": paths.code_hashes(*CODE_FILES),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__,
                     "usd-core": importlib.metadata.version("usd-core")},
    }
    paths.write_new(manifest_path, paths.json_bytes(manifest))
    return manifest


def part_material(name: str, kind: str, host: int, plywood_seed) -> str:
    """The look.MATERIALS key of the part mesh name (its prim's name) of kind with host: "film" or "raw" for a panel or
    the deck, by look.plywood_film(plywood_seed, host), the browser's draw per host element (app.js 581 and 600), and
    the mesh's own name for every other mesh (kicker, soldier, clamp_<k>, tie, bar, outer_<k>, inner, base and head)."""
    if kind in ("panel", "deck"):
        return "film" if look.plywood_film(plywood_seed, host) else "raw"
    return name


def material_path(key: str) -> str:
    """The path of the material of look.MATERIALS[key] in a draw stage (scene_usd.material_path): the base scene's
    material of its texture set for a key of BASE_KEYS, else the stage's own /World/Looks/<set>_<key>, which lies in
    the look variants. ValueError for a key that look.MATERIALS does not name (minor 218)."""
    if key not in look.MATERIALS:
        raise ValueError(f"no part material {key!r}; look.MATERIALS names {', '.join(look.MATERIALS)}")
    material = look.MATERIALS[key]
    return scene_usd.material_path(material.set if key in BASE_KEYS else f"{material.set}_{key}")


def _write_dome(path: str, el, az) -> dict:
    """Write look.dome_texture(el, az) as the new Radiance file path: cv2.imwrite after cv2.cvtColor from RGB to BGR
    (row 0 at the top) into the file, which is created exclusively first (FileExistsError when it exists). Returns
    {"path" (absolute, forward slashes), "sha256" (of the file as written, read back through paths.read_bytes)}."""
    bgr = cv2.cvtColor(look.dome_texture(el, az), cv2.COLOR_RGB2BGR)
    with open(paths.check_writable(path), "xb"):
        pass
    if not cv2.imwrite(paths.check_writable(path), bgr):
        raise OSError(f"{path}: cv2.imwrite could not write the dome texture")
    return {"path": paths.posix(path), "sha256": paths.sha256(paths.read_bytes(path))}


def digest(stage_path: str) -> dict:
    """The digest of the part prims of the stage file stage_path, read from its own root layer through
    paths.check_allowed, its sublayers never composed (minor 138): {prim path: {"points_sha256" (the sha256 of its
    points as little-endian float32 bytes), "class" (its class label; its labels joined by "," should it have
    several), "host" (its cmp:host), "value" (its value in inst.png, host + 1)}} for each prim spec under /World/Parts
    that carries a class label, in path order."""
    layer = Sdf.Layer.FindOrOpen(paths.check_allowed(stage_path))
    if layer is None:
        raise ValueError(f"{stage_path}: not a USD layer")
    found = {}

    def visit(spec) -> None:
        for child in spec.nameChildren:
            visit(child)
        label = spec.attributes.get(scene_usd.LABEL_ATTR)
        if label is None or not label.default:
            return
        points = np.ascontiguousarray(spec.attributes["points"].default, dtype="<f4")
        host = spec.attributes["cmp:host"].default
        found[str(spec.path)] = {"points_sha256": paths.sha256(points.tobytes()), "class": ",".join(label.default),
                                 "host": host, "value": _value(host)}
    root = layer.GetPrimAtPath(PARTS_PATH)
    if root is not None:
        visit(root)
    return dict(sorted(found.items()))


def _value(instance_id: int) -> int:
    """The value in inst.png of a prim of the instance instance_id: instance_id + 1 (0 is the ground's and the sky's),
    as for the base scene's element prims."""
    return instance_id + 1


def _effective(pkg: scene_pkg.ScenePackage, record: dict) -> states.Effective:
    """The draw's states from its frame record (module docstring); ValueError when the record has another number of
    storey records than the scene has storeys, or when the storey records' state, slab_above and floor are not the
    port's."""
    storeys, draw = record["storeys"], record["scene_draw"]
    n = len(storeys)
    if n != len(pkg.meta["storeys"]):
        raise ValueError(f"draw {record['draw']}: {n} storey records for the {len(pkg.meta['storeys'])} storeys of the "
                         f"scene")
    eff = states.effective_for_draw(pkg.elements, n, draw["requested"], [s["mixed"] for s in storeys],
                                    draw["seeds"]["geometry"])
    if [(s["state"], s["slab_above"], s["floor"]) for s in storeys] != list(zip(eff.state, eff.slab_above, eff.floor)):
        raise ValueError(f"draw {record['draw']}: the storey records' states are not the port's")
    return eff


def _part_meshes(drawn: parts.DrawParts, inset: bool) -> list[tuple[str, str, int, meshes.Mesh]]:
    """The draw's part meshes as (prim path, kind, cmp:host, Mesh) in the stage's order (module docstring), without
    the meshes that have no triangle. With inset, each panel box is 2 x labels.PANEL_INSET_M smaller in each size."""
    hosts = collections.defaultdict(dict)      # host id: {(kind position, colour index): (prim name, kind, meshes)}
    for host, vp in drawn.vertical.items():
        clamps = [i for i, b in enumerate(vp.boxes) if b.part == "clamp"]
        colour_of = dict(zip(clamps, drawn.clamp_colour[host], strict=True))        # minor 140
        for i, b in enumerate(vp.boxes):
            k = colour_of.get(i, 0)
            cut = 2 * labels.PANEL_INSET_M if inset and b.part == "panel" else 0.0
            name = f"clamp_{k}" if b.part == "clamp" else b.part
            hosts[host].setdefault((_HOST_KINDS.index(b.part), k), (name, b.part, []))[2].append(
                meshes.box_mesh(b.cx, b.cy, b.cz, b.sx - cut, b.sy - cut, b.sz - cut, b.yaw, _BOX_UV[b.part]))
        if vp.bars:
            hosts[host][(_HOST_KINDS.index("bar"), 0)] = (
                "bar", "bar", [meshes.bar_mesh(r.x, r.y, r.z0, r.z1, r.size) for r in vp.bars])
    for host, items in drawn.deck.items():
        hosts[host][(_HOST_KINDS.index("deck"), 0)] = ("deck", "deck", [
            meshes.plate_mesh(i.ring, i.holes, i.z0, i.z1) if isinstance(i, parts.Plate)
            else meshes.box_mesh(i.cx, i.cy, i.cz, i.sx, i.sy, i.sz, i.yaw, "merged") for i in items])
    out = []
    for host in sorted(hosts):
        for key in sorted(hosts[host]):
            name, kind, group = hosts[host][key]
            out.append((f"{PARTS_PATH}/E{host:04d}/{name}", kind, host, meshes.merge(group)))
    for prop, k in zip(drawn.props, drawn.prop_colour, strict=True):
        for part in parts.prop_parts(prop):
            mesh = (meshes.bar_mesh(part.x, part.y, part.z0, part.z1, part.size) if part.shape == "cyl" else
                    meshes.box_mesh(part.x, part.y, (part.z0 + part.z1) / 2, part.size, part.size, part.z1 - part.z0,
                                    0.0, "instanced"))
            name = f"outer_{k}" if part.kind == "outer" else part.kind
            out.append((f"{PARTS_PATH}/Prop_{prop.i:04d}/{name}", "prop", prop.id, mesh))
    return [entry for entry in out if len(entry[3].points)]


def _stage(base_usd: str, site_usd_path: str, hidden: list[str], part_meshes: list, keys: list[str], textures: dict,
           pbr_index: dict, look_value: str) -> Usd.Stage:
    """The draw's stage in memory over the site layer site_usd_path and the base USD file base_usd, sublayered in that
    order (module docstring): an invisible over at each prim path of hidden, the coloured materials of keys (the
    look.MATERIALS key of each part mesh, part_material's) inside the look variants of /World/Looks (browser: from the
    texture sets of textures, scene_usd.load_textures', as M2 writes them; realistic: scene_usd.define_pbr with the
    record that pbr_index's realistic table names, at wear level PART_WEAR), the root layer's selection look_value,
    then /World/Parts with the part meshes of _part_meshes, each under the Xform of its host or prop and bound to
    material_path of its key. ValueError when the base lacks a white material that keys name."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    layer = stage.GetRootLayer()
    layer.subLayerPaths.append(site_usd_path)
    layer.subLayerPaths.append(base_usd)
    layer.defaultPrim = scene_usd.WORLD_PATH.lstrip("/")
    for path in hidden:
        UsdGeom.Imageable(stage.OverridePrim(path)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    used = set(keys)
    coloured = [key for key in look.MATERIALS if key in used and key not in BASE_KEYS]
    for value in scene_usd.LOOKS:
        with scene_usd.look_edit(stage, scene_usd.LOOKS_PATH, value):
            for key in coloured:
                material = look.MATERIALS[key]
                if value == "realistic":
                    scene_usd.define_pbr(stage, material_path(key), *site_usd._realistic(pbr_index, key, PART_WEAR))
                else:
                    scene_usd.define_material(stage, material_path(key), textures["sets"][material.set], material)
    stage.GetPrimAtPath(scene_usd.LOOKS_PATH).GetVariantSets().GetVariantSet(scene_usd.LOOK_SET).SetVariantSelection(
        look_value)
    materials = {}
    for key in (key for key in look.MATERIALS if key in used):
        path = material_path(key)
        materials[key] = UsdShade.Material(stage.GetPrimAtPath(path))
        if not materials[key]:
            raise ValueError(f"{base_usd}: no material {path}")
    UsdGeom.Xform.Define(stage, PARTS_PATH)
    made = set()
    for (path, kind, host, mesh), key in zip(part_meshes, keys, strict=True):
        parent = path.rsplit("/", 1)[0]
        if parent not in made:
            UsdGeom.Xform.Define(stage, parent)
            made.add(parent)
        _part_mesh(stage, path, mesh, kind, host, materials[key])
    return stage


def _part_mesh(stage: Usd.Stage, path: str, mesh: meshes.Mesh, kind: str, host: int,
               material: UsdShade.Material) -> None:
    """A part Mesh at path (module docstring): the non-indexed triangles of mesh with their faceVarying normals and st,
    the class label labels.PART_CLASS[kind], cmp:host and cmp:kind, and material bound."""
    n = len(mesh.points)
    usd = UsdGeom.Mesh.Define(stage, path)
    usd.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh.points))
    usd.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(n // 3, 3, dtype=np.int32)))
    usd.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(n, dtype=np.int32)))
    usd.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(mesh.normals))
    usd.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.PrimvarsAPI(usd).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray.FromNumpy(mesh.st))
    usd.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    usd.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    usd.CreateDoubleSidedAttr(True)
    usd.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([mesh.points.min(axis=0), mesh.points.max(axis=0)])))
    prim = usd.GetPrim()
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    scene_usd.apply_class_label(prim, labels.PART_CLASS[kind])
    prim.CreateAttribute("cmp:host", Sdf.ValueTypeNames.Int).Set(host)
    prim.CreateAttribute("cmp:kind", Sdf.ValueTypeNames.Token).Set(kind)


def _draw_records(listing: dict, name: str, wanted: list[str] | None) -> dict[str, dict]:
    """{draw key: the draw's first frame record} for the draws of frames.json's content listing, in its order, or for
    those of wanted. ValueError when listing is not the list of the dataset name on the base scene, when a draw of
    wanted has no record, or when the records of a draw disagree on scene_draw or storeys."""
    if (listing.get("dataset"), listing.get("scene")) != (name, paths.SCENE_ID):
        raise ValueError(f"frames.json of {name} names the dataset {listing.get('dataset')!r} and the scene "
                         f"{listing.get('scene')!r}, not {name!r} and {paths.SCENE_ID!r}")
    grouped = {}
    for record in listing["frames"]:
        grouped.setdefault(record["draw"], []).append(record)
    missing = [key for key in wanted or () if key not in grouped]
    if missing:
        raise ValueError(f"frames.json of {name} has no draw {', '.join(missing)}")
    out = {}
    for key, group in grouped.items():
        if wanted is not None and key not in wanted:
            continue
        first = group[0]
        if any(r["scene_draw"] != first["scene_draw"] or r["storeys"] != first["storeys"] for r in group[1:]):
            raise ValueError(f"draw {key}: its frame records disagree on scene_draw or storeys")
        out[key] = first
    return out


def _draw_keys(text: str) -> list[str]:
    """--draws: the comma-separated draw keys, each one folder name (paths.folder_name)."""
    return [paths.folder_name(key, "draw") for key in text.split(",")]


def main(argv: list[str] | None = None) -> None:
    """Write the draw stages of --dataset, each draw of paths.frames_json(dataset) (or of --draws) in both flavours
    (or --flavour), over the base manifest --base (by default ISX_OUT/m3/scene/<scene>/manifest.json), as
    paths.run_folder("stages", dataset, variant)/<draw>/<flavour>/ (--variant, default carryover; write_draw with the
    draw's first frame record); print a line per
    draw and a summary, and append a line to LOG.md with paths.log_line. Before anything is written: ValueError from
    _draw_records, FileExistsError with the rename instruction for the first of those folders that exists, and
    ValueError from _effective for a draw whose storey records are not the port's states."""
    ap = argparse.ArgumentParser(description="Write one USD stage per scene draw and flavour of a dataset's "
                                             "reference frames, the parts of its construction states with their "
                                             "materials over the base scene, the inset flavour lit by the draw's sun "
                                             "and sky, to D:/isaac/out/m3/<variant>/stages/<dataset>/<draw>/<flavour>/.")
    ap.add_argument("--dataset", required=True, type=lambda text: paths.folder_name(text, "dataset"),
                    help="a dataset with work/out/isaac/m3/<dataset>/frames.json, e.g. gercekci-v2")
    ap.add_argument("--variant", default=paths.VARIANTS[0], choices=paths.VARIANTS,
                    help="the render variant whose stages are written")
    ap.add_argument("--base", help="the base scene's manifest.json (default: "
                                   "D:/isaac/out/m3/scene/e5127354c1703815/manifest.json)")
    ap.add_argument("--draws", type=_draw_keys,
                    help="only these draws of frames.json, comma separated, e.g. c000_d00,c052_d09")
    ap.add_argument("--flavour", choices=(*FLAVOURS, "both"), default="both", help="the flavours to write (both)")
    args = ap.parse_args(argv)
    began = time.perf_counter()
    name = args.dataset
    base = os.path.abspath(args.base or f"{paths.milestone_isx()}/scene/{paths.SCENE_ID}/{scene_usd.MANIFEST_NAME}")
    records = _draw_records(paths.read_json(paths.frames_json(name)), name, args.draws)
    flavours = FLAVOURS if args.flavour == "both" else (args.flavour,)
    folder = paths.run_folder("stages", name, args.variant)
    settings = VARIANT_SETTINGS[args.variant]
    base_sha = paths.sha256(paths.read_bytes(base))
    for draw in records:
        for flavour in flavours:
            if os.path.lexists(f"{folder}/{draw}/{flavour}"):
                raise FileExistsError(paths.rename_text(f"{folder}/{draw}/{flavour}"))
        site_folder = f"{folder}/{draw}/{SITE_FOLDER}"
        if os.path.lexists(site_folder):       # reused only when it lies over this base
            earlier = paths.read_json(f"{site_folder}/{site_usd.SITE_JSON}")
            if earlier.get("base", {}).get("manifest_sha256") != base_sha:
                raise FileExistsError(paths.rename_text(site_folder))
    pkg = scene_pkg.load_scene(os.path.join(paths.SCENES_DIR, paths.SCENE_ID))
    for record in records.values():
        _effective(pkg, record)                # every draw's storey records are checked before a stage is written
    by_class, prims, hidden = collections.Counter(), 0, 0
    site_kinds, site_classes, site_items, site_meshes, site_triangles, size = (collections.Counter(),
                                                                               collections.Counter(), 0, 0, 0, 0)
    for draw, record in records.items():
        eff = _effective(pkg, record)
        site_json = f"{folder}/{draw}/{SITE_FOLDER}/{site_usd.SITE_JSON}"
        if os.path.lexists(f"{folder}/{draw}/{SITE_FOLDER}"):          # a site layer of an earlier run, reused
            site = paths.read_json(site_json)
        else:
            site = site_usd.write_site(pkg, eff, parts.draw_parts(pkg, eff), record,
                                       f"{folder}/{draw}/{SITE_FOLDER}", settings, base)
        made = [write_draw(pkg, base, record, f"{folder}/{draw}/{flavour}", flavour, site_json, settings["look"])
                for flavour in flavours]
        counts, count_hidden = made[0]["counts"], len(made[0]["hidden"])
        for other in made[1:]:                 # minor 136: the flavours hold the same prims, checked
            if other["counts"] != counts or other["hidden"] != made[0]["hidden"]:
                raise ValueError(f"draw {draw}: the flavours' part counts or hidden bodies differ")
        by_class.update(counts["by_class"])
        prims += counts["prims"]
        hidden += count_hidden
        site_kinds.update(site["counts"]["by_kind"])
        site_classes.update(site["counts"]["by_class"])
        site_items += site["counts"]["items"]
        site_meshes += site["counts"]["meshes"]
        site_triangles += site["counts"]["triangles"]
        size += sum(os.path.getsize(f) for f in (site["usd"], *(m["usd"] for m in made)))
        print(f"{draw}: {counts['prims']} part prims, {count_hidden} bodies hidden, {site['counts']['items']} site "
              f"items in {site['counts']['meshes']} meshes", flush=True)
    seconds = round(time.perf_counter() - began)
    stages = len(records) * len(flavours)
    plural = "s" if len(flavours) > 1 else ""
    lights = ", and ".join(LIGHTS_TEXT[flavour] for flavour in flavours)
    kinds_text = paths.joined([f"{n} {k}" for k, n in site_kinds.items()]) if site_kinds else "none"
    classes_text = paths.joined([f"{n} {c}" for c, n in site_classes.items()]) if site_classes else "none"
    paths.log_line(f"The draw stages (draw_usd.py) of {len(records)} scene draws of {name} were written in the "
                   f"{' and '.join(flavours)} flavour{plural} to {folder}, {stages} stages in "
                   f"{seconds} s, over the base scene {paths.posix(base)}, in the {args.variant} variant (the "
                   f"{settings['look']} look, {len(settings['added'])} added kinds shown, floor dirt "
                   f"{'on' if settings['dirt'] else 'off'}). In each flavour the draws held {prims} part "
                   f"prims ({paths.joined([f'{by_class[c]} {c}' for c in PART_CLASSES])} prims) and hid {hidden} "
                   f"element bodies. {lights[0].upper()}{lights[1:]}. Their site layers held {site_items} items "
                   f"({kinds_text}; by class {classes_text}) in {site_meshes} meshes of {site_triangles} triangles, "
                   f"and the site layers and stages took {size / 1e6:.1f} MB.")
    print(f"{name}: {stages} stages of {len(records)} draws ({' and '.join(flavours)}) in {folder}, {seconds} s; per "
          f"flavour {prims} part prims ({', '.join(f'{c} {by_class[c]}' for c in PART_CLASSES)}) and {hidden} hidden "
          f"bodies; {site_items} site items in {site_meshes} meshes")


if __name__ == "__main__":
    main()
