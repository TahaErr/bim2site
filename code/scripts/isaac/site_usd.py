"""The site layer of a scene draw (M3 Task 12): the browser simulator's site content and M3's added kinds as labelled
meshes under /World/Site, with their materials in the look variants of /World/Looks and the floor dirt's bindings,
written as site.usdc with its record site.json, for the draw stages (draw_usd.py) to sublayer over the base scene.

write_site(pkg, eff, drawn, draw_record, out_dir, settings, base_manifest_path) lays the draw's site content out as
the page does (clutter.page_layout of the record's scene_draw, the generator's call: no vehicle disc) and the added
kinds after it (site_extra.added_page_layout), builds every item's model (figures.figure for worker and worker_low
items, site_models.item_model for the others, in the item frame) and writes, before anything else is written having
checked the guards, the out folder (absent), the base manifest (of pkg, today's scene_usd code, its textures.json and
pbr.json unchanged: scene_usd.load_textures and load_pbr) and the page's props against drawn.props:
- site.usdc: /World (Xform, the default prim) with /World/Site (Xform), one Xform per group (GROUP_PATHS) and per kind
  with items (CLUTTER_KINDS and site_extra.ADDED_KINDS order), an Xform per item (item_path) and under it one Mesh per
  material key named <key>_v<k>, k = pbr.wear_of of the item (one wear level per item, shared by its keys): world
  float32 points (shapes.to_world on the item's storey floor_top), faceVarying normals and st, extent, doubleSided,
  subdivisionScheme none, orientation rightHanded, the class label of the item's cls, cmp:host (Int: the item id),
  cmp:kind, cmp:subkind (Token, "" for none) and cmp:group (Token), and the material /World/Looks/Site/<key>_v<k>
  bound. No Xform carries a label and no prim is instanceable. A prop field's props (which the page never places,
  since it skips every storey where one could stand) get an Xform each with the ids of page_layout's field_prop_ids,
  after every browser item. The scope of an added kind is invisible unless settings["added"] holds it. The materials
  lie inside the look variants of /World/Looks (scene_usd.look_edit; the layer holds no selection): in "browser" as
  pbr.BROWSER_SITE gives each key (a flat colour by scene_usd.define_flat, or M2's texture set with its colour
  multiplier by scene_usd.define_material), in "realistic" by scene_usd.define_pbr with the record that pbr.json's
  realistic table names for the key and its family's maps at wear level k. With settings["dirt"], each slab mesh of
  the base (dirt_meshes), whole, binds /World/Looks/slab_dirt_<k> (k of site_extra.dirt_slabs) by a plain opinion
  outside any variant; the base binds /World/Looks/slab (M3 Task 13's late round: no floor_top subsets).
- site.json, last: {"dataset", "draw", "variant" (the name of VARIANT_SETTINGS whose settings these are, or
  "custom"), "scene_draw", "settings", "layout" {"seed", "scene_seed", "density", "first_id", "per_storey", "props"
  [[storey, id, x, y, z0, z1]], "keep_out"}, "items" [{"id", "group", "kind", "subkind", "storey", "cls", "obb",
  "z0", "z1", "collide", "parts", "side" {"x", "y", "yaw"}, "pose", "wear", "meshes" (paths), "prop_ids" (a prop
  field's)}] (the browser items in layout order, then the added ones), "groups" {group: {"path", "label", "on",
  "kinds": {kind: {"path" (None without items), "label", "count", "on"}}}} (the labels of clutter.KIND_TR and
  site_extra.ADDED_TR, so that a viewer needs neither module), "dirt" {"label", "meshes" {slab mesh path: {"off"
  (/World/Looks/slab), "on" (/World/Looks/slab_dirt_<k>)}}, "default", "slabs" {slab id: k}}, "looks" {"path",
  "set", "values"}, "path_value" {mesh path: its item's id + 1}, "counts" {"by_class" (items), "by_kind" (items),
  "items", "meshes", "triangles"}, "digest", "digest_sha256", "base" {"manifest", "manifest_sha256"}, "pbr" {"path",
  "sha256"}, "textures" {"path", "sha256"}, "usd", "usd_sha256", "code", "versions"}; paths absolute with forward
  slashes.
site_digest(path) reads site.usdc's own layer (paths.check_allowed, never composing): {labelled mesh path under
/World/Site: {"points_sha256", "class", "host", "kind", "value"}} in path order.
The module reads through paths.check_allowed and writes through paths.check_writable (the layer by
scene_usd.export_new, site.json by paths.write_new); it runs in the project environment (usd-core).
"""
from __future__ import annotations

import collections
import importlib.metadata
import os
import platform
from typing import NamedTuple

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

import clutter
import figures
import labels
import look
import paths
import pbr
import scene_usd
import shapes
import site_extra
import site_models

SITE_PATH = "/World/Site"
GROUP_PATHS = {"browser": "/World/Site/Browser", "added": "/World/Site/Added"}
SITE_LOOKS = "/World/Looks/Site"
SITE_NAME, SITE_JSON = "site.usdc", "site.json"
GROUP_TR = {"browser": "Şantiye nesneleri", "added": "Eklenen nesneler"}
GROUP_KINDS = {"browser": clutter.CLUTTER_KINDS, "added": site_extra.ADDED_KINDS}
# the render variants' site settings: the materials' look, the added kinds shown and the floor dirt
VARIANT_SETTINGS = {"carryover": {"look": "browser", "added": (), "dirt": False},
                    "full": {"look": "realistic", "added": site_extra.ADDED_KINDS, "dirt": True}}
MAX_VALUE = 65535                              # the largest value of inst.png
# site_usd.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("site_usd.py", "clutter.py", "figures.py", "labels.py", "look.py", "paths.py", "pbr.py", "scene_usd.py",
              "shapes.py", "site_extra.py", "site_models.py", "jsnum.py", "parts.py", "states.py", "meshes.py",
              "inset.py", "scene_pkg.py")


def dirt_meshes(base: dict) -> dict:
    """{slab mesh path: slab id} of a base manifest: its elements of role slab, the meshes that the floor dirt binds
    whole."""
    return {e["path"]: e["id"] for e in base["elements"] if e["role"] == "slab"}


def item_path(group: str, kind: str, item_id: int) -> str:
    """The Xform path of an item: GROUP_PATHS[group]/<kind>/Item_<id, 5 digits>."""
    return f"{GROUP_PATHS[group]}/{kind}/Item_{item_id:05d}"


class Entry(NamedTuple):
    """One Xform of the site: the layout record item, its group and kind, the Xform's id (the item's, or a prop's of a
    prop field), its path and the clutter.Side of its model (a prop's own parts for a prop field)."""
    item: dict
    group: str
    kind: str
    xform_id: int
    path: str
    side: clutter.Side


def site_entries(page: clutter.PageLayout, added: clutter.Layout) -> list[Entry]:
    """The Xforms of the site in id order: the browser items of page in layout order, a prop field's props (each its
    clutter.PROP_PARTS parts and its id of page.field_prop_ids) after every browser item, then added's items."""
    out, props = [], []
    for it in page.layout.items:
        side = page.layout.side[it["id"]]
        if it["kind"] == "prop_field":
            for j, prop_id in enumerate(page.field_prop_ids[it["id"]]):
                local = side.local[j * clutter.PROP_PARTS:(j + 1) * clutter.PROP_PARTS]
                props.append(Entry(it, "browser", it["kind"], prop_id, item_path("browser", it["kind"], prop_id),
                                   side._replace(local=local)))
        else:
            out.append(Entry(it, "browser", it["kind"], it["id"], item_path("browser", it["kind"], it["id"]), side))
    out += props
    for it in added.items:
        out.append(Entry(it, "added", it["kind"], it["id"], item_path("added", it["kind"], it["id"]),
                         added.side[it["id"]]))
    return out


def _models(entry: Entry, scene_seed, clutter_seed) -> list:
    """The ModelMeshes of an entry; ValueError when a key occurs twice (the second mesh would replace the first)."""
    item = entry.item if entry.xform_id == entry.item["id"] else {**entry.item, "id": entry.xform_id}
    if entry.kind in ("worker", "worker_low"):
        models = figures.figure(item, entry.side, scene_seed, clutter_seed)
    else:
        models = site_models.item_model(item, entry.side, scene_seed, clutter_seed)
    keys = [m.key for m in models]
    twice = sorted({key for key in keys if keys.count(key) > 1})
    if twice:
        raise ValueError(f"item {entry.xform_id} ({entry.kind}): its model holds the key {', '.join(twice)} twice")
    return models


def _settings(settings: dict) -> dict:
    """settings checked: {"look" (scene_usd.LOOKS), "added" (site_extra.ADDED_KINDS, as a list), "dirt" (bool)}."""
    look_value, added, dirt = settings.get("look"), settings.get("added"), settings.get("dirt")
    if look_value not in scene_usd.LOOKS or not isinstance(dirt, bool) or added is None or any(
            kind not in site_extra.ADDED_KINDS for kind in added):
        raise ValueError(f"site settings {settings!r}: expected a look of {scene_usd.LOOKS}, added kinds of "
                         f"{site_extra.ADDED_KINDS} and a dirt flag")
    return {"look": look_value, "added": [k for k in site_extra.ADDED_KINDS if k in added], "dirt": dirt}


def _variant(settings: dict) -> str:
    for name, known in VARIANT_SETTINGS.items():
        if _settings(known) == settings:
            return name
    return "custom"


def base_indexes(base: dict, base_manifest_path: str) -> tuple[dict, dict]:
    """(scene_usd.load_textures, scene_usd.load_pbr) of the texture and realistic indexes that the base manifest base
    records, once its code hashes are today's scene_usd.CODE_FILES and both indexes still have the recorded sha256;
    ValueError otherwise."""
    code, entries = base.get("code"), (base.get("textures"), base.get("pbr"))
    if not isinstance(code, dict) or not all(isinstance(e, dict) and isinstance(e.get("path"), str) for e in entries):
        raise ValueError(f"{base_manifest_path}: not a base scene of M3 (it records no code hashes, textures.json or "
                         "pbr.json); write one with scene_usd.py")
    today = paths.code_hashes(*scene_usd.CODE_FILES)
    if code != today:
        changed = sorted(name for name in {*code, *today} if code.get(name) != today.get(name))
        raise ValueError(f"{base_manifest_path}: its base scene was written by other code than today's "
                         f"scene_usd.CODE_FILES ({', '.join(changed)}); write it again with scene_usd.py")
    loaded = scene_usd.load_textures(entries[0]["path"]), scene_usd.load_pbr(entries[1]["path"])
    for index, entry in zip(loaded, entries):
        if index["sha256"] != entry.get("sha256"):
            raise ValueError(f"{entry['path']} has the sha256 {index['sha256']}, not the {entry.get('sha256')} over "
                             f"which the base scene {base_manifest_path} was written")
    return loaded


def _realistic(pbr_index: dict, key: str, k: int) -> tuple:
    """(record, maps, packed_scale) of the site material key at wear level k from pbr.json; ValueError when missing."""
    name = pbr_index["realistic"].get(key)
    record = pbr_index["records"].get(name) if isinstance(name, str) else None
    if not isinstance(record, dict):
        raise ValueError(f"{pbr_index['path']}: no record for the site material {key!r}")
    wear = scene_usd.PBR_WEARS[k]
    maps = {}
    for kind, map_name in (("colour", name), ("packed", record["family"]), ("normal", record["family"])):
        entry = pbr_index["maps"].get((map_name, wear, kind))
        if entry is None:
            raise ValueError(f"{pbr_index['path']}: no {kind} map {map_name!r} at {wear} for the site material {key!r}")
        maps[kind] = entry["file"]
    maps["tile_m"] = pbr_index["maps"][(name, wear, "colour")]["tile_m"]
    scale = (pbr_index["scales"].get(name) or {}).get(wear)
    if not (isinstance(scale, list) and len(scale) == 4):
        raise ValueError(f"{pbr_index['path']}: no packed scale of {name!r} at {wear}")
    return record, maps, tuple(float(v) for v in scale)


def _browser_material(stage: Usd.Stage, path: str, key: str, textures: dict) -> None:
    entry = pbr.BROWSER_SITE[key]
    if entry[0] == "flat":
        scene_usd.define_flat(stage, path, entry[1], entry[2], entry[3])
    else:
        _, set_name, multiplier, metalness = entry
        scene_usd.define_material(stage, path, textures["sets"][set_name], look.Material(set_name, metalness,
                                                                                         tuple(multiplier)))


def _site_mesh(stage: Usd.Stage, path: str, mesh, entry: Entry, material_path: str) -> None:
    """A site Mesh at path (module docstring) of the world mesh (shapes.to_world's)."""
    t = Sdf.ValueTypeNames
    n = len(mesh.points)
    usd = UsdGeom.Mesh.Define(stage, path)
    usd.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(mesh.points, np.float32)))
    usd.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(n // 3, 3, dtype=np.int32)))
    usd.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(n, dtype=np.int32)))
    usd.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(mesh.normals, np.float32)))
    usd.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.PrimvarsAPI(usd).CreatePrimvar("st", t.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(mesh.st, np.float32)))
    usd.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    usd.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    usd.CreateDoubleSidedAttr(True)
    pts = np.asarray(mesh.points, np.float32)
    usd.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([pts.min(axis=0), pts.max(axis=0)])))
    prim = usd.GetPrim()
    scene_usd.apply_class_label(prim, entry.item["cls"])
    prim.CreateAttribute("cmp:host", t.Int).Set(int(entry.xform_id))
    prim.CreateAttribute("cmp:kind", t.Token).Set(entry.kind)
    prim.CreateAttribute("cmp:subkind", t.Token).Set(entry.item.get("subkind") or "")
    prim.CreateAttribute("cmp:group", t.Token).Set(entry.group)
    UsdShade.MaterialBindingAPI.Apply(prim)
    prim.CreateRelationship("material:binding", False).SetTargets([Sdf.Path(material_path)])


def write_site(pkg, eff, drawn, draw_record: dict, out_dir: str, settings: dict, base_manifest_path: str) -> dict:
    """Write the site layer of draw_record (module docstring) into the new folder out_dir and return site.json's
    content. Before anything is written: PermissionError from the guards, FileExistsError with the rename instruction
    when out_dir exists, ValueError for settings that are not a look, added kinds and a dirt flag, for a base manifest
    of another package or not of M3 with today's code and unchanged indexes, for page props other than drawn.props,
    for a model with a key twice, for a material that pbr.json cannot make and for a value above MAX_VALUE."""
    settings = _settings(settings)
    folder = os.path.abspath(out_dir)
    site_path, json_path = (os.path.join(folder, name) for name in (SITE_NAME, SITE_JSON))
    for path in (site_path, json_path):
        paths.check_allowed(paths.check_writable(path))      # on the strings only: nothing is opened
    if os.path.lexists(out_dir):
        raise FileExistsError(paths.rename_text(out_dir))
    raw = paths.read_bytes(base_manifest_path)
    base = paths.decode_json(raw, base_manifest_path)
    if base.get("scene_sha256") != pkg.sha256:
        raise ValueError(f"{base_manifest_path}: a base scene of another scene package than {pkg.folder}")
    textures, pbr_index = base_indexes(base, base_manifest_path)
    scene_draw = draw_record["scene_draw"]
    seeds = scene_draw["seeds"]
    page = clutter.page_layout(pkg, eff, scene_draw)
    if [(p.id, p.x, p.y, p.z0, p.z1) for _, p in page.props] != [(p.id, p.x, p.y, p.z0, p.z1) for p in drawn.props]:
        raise ValueError(f"draw {draw_record['draw']}: the page's props are not the draw's parts' props")
    added = site_extra.added_page_layout(page, eff)
    entries = site_entries(page, added)
    top = max((e.xform_id for e in entries), default=-1) + 1
    if top > MAX_VALUE:
        raise ValueError(f"draw {draw_record['draw']}: a site id reaches the value {top}, above {MAX_VALUE}")
    scene_seed, clutter_seed = seeds["geometry"], seeds["clutter"]
    storeys = pkg.meta["storeys"]
    built = []
    for e in entries:
        wear = pbr.wear_of(scene_seed, clutter_seed, e.xform_id)
        floor_top = float(storeys[e.item["storey"]]["floor_top"])
        meshes = [(m.key, shapes.to_world(m.mesh, e.side, floor_top)) for m in _models(e, scene_seed, clutter_seed)]
        built.append((e, wear, meshes))
    keys = list(dict.fromkeys((key, wear) for _, wear, meshes in built for key, _ in meshes))
    realistic = {(key, k): _realistic(pbr_index, key, k) for key, k in keys}
    for key, _ in keys:
        if key not in pbr.BROWSER_SITE:
            raise ValueError(f"no browser look of the site material {key!r}")
    levels = site_extra.dirt_slabs(page.scene, clutter_seed, scene_seed)
    slab_meshes = dirt_meshes(base)
    if settings["dirt"] and not slab_meshes:
        raise ValueError(f"{base_manifest_path}: the floor dirt is on and the base has no slab mesh to bind it to")
    stage = _stage(built, keys, realistic, textures, settings, slab_meshes, levels)     # held while exported
    paths.make_folder(folder)
    scene_usd.export_new(stage, site_path)
    found = site_digest(site_path)
    record = _record(draw_record, settings, page, added, built, slab_meshes, levels, scene_seed, clutter_seed)
    record.update({
        "digest": found, "digest_sha256": paths.sha256(paths.json_bytes(found)),
        "base": {"manifest": paths.posix(os.path.abspath(base_manifest_path)), "manifest_sha256": paths.sha256(raw)},
        "pbr": {"path": pbr_index["path"], "sha256": pbr_index["sha256"]},
        "textures": {"path": textures["path"], "sha256": textures["sha256"]},
        "usd": paths.posix(site_path), "usd_sha256": paths.sha256(paths.read_bytes(site_path)),
        "code": paths.code_hashes(*CODE_FILES),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "usd-core": importlib.metadata.version("usd-core")}})
    paths.write_new(json_path, paths.json_bytes(record))
    return paths.decode_json(paths.json_bytes(record), json_path)


def _stage(built: list, keys: list, realistic: dict, textures: dict, settings: dict, slab_meshes: dict,
           levels: dict) -> Usd.Stage:
    """The site layer's stage in memory (module docstring)."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, scene_usd.WORLD_PATH).GetPrim()
    stage.SetDefaultPrim(world)
    UsdGeom.Scope.Define(stage, scene_usd.LOOKS_PATH)
    for value in scene_usd.LOOKS:
        with scene_usd.look_edit(stage, scene_usd.LOOKS_PATH, value):
            UsdGeom.Scope.Define(stage, SITE_LOOKS)
            for key, k in keys:
                path = f"{SITE_LOOKS}/{key}_v{k}"
                if value == "browser":
                    _browser_material(stage, path, key, textures)
                else:
                    scene_usd.define_pbr(stage, path, *realistic[(key, k)])
    UsdGeom.Xform.Define(stage, SITE_PATH)
    for group in ("browser", "added"):
        mine = [b for b in built if b[0].group == group]
        if not mine:
            continue
        UsdGeom.Xform.Define(stage, GROUP_PATHS[group])
        for kind in GROUP_KINDS[group]:
            of_kind = [b for b in mine if b[0].kind == kind]
            if not of_kind:
                continue
            scope = UsdGeom.Xform.Define(stage, f"{GROUP_PATHS[group]}/{kind}")
            if group == "added" and kind not in settings["added"]:
                scope.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            for entry, wear, meshes in sorted(of_kind, key=lambda b: b[0].xform_id):
                UsdGeom.Xform.Define(stage, entry.path)
                for key, mesh in meshes:
                    _site_mesh(stage, f"{entry.path}/{key}_v{wear}", mesh, entry, f"{SITE_LOOKS}/{key}_v{wear}")
    if settings["dirt"]:
        for mesh_path, slab in slab_meshes.items():
            over = stage.OverridePrim(mesh_path)
            over.CreateRelationship("material:binding", False).SetTargets(
                [Sdf.Path(scene_usd.material_path(scene_usd.DIRT_NAMES[levels[slab]]))])
    return stage


def _record(draw_record, settings, page, added, built, slab_meshes, levels, scene_seed, clutter_seed) -> dict:
    """site.json's fields from "dataset" to "counts" (module docstring)."""
    scene_draw = draw_record["scene_draw"]
    meshes_of = collections.defaultdict(list)
    triangles, path_value = 0, {}
    for entry, wear, meshes in built:
        for key, mesh in meshes:
            path = f"{entry.path}/{key}_v{wear}"
            meshes_of[id(entry.item)].append(path)
            path_value[path] = entry.xform_id + 1
            triangles += len(mesh.points) // 3
    groups_of = [(it, "browser", page.layout.side[it["id"]]) for it in page.layout.items]
    groups_of += [(it, "added", added.side[it["id"]]) for it in added.items]
    items = []
    for it, group, side in groups_of:
        record = {"id": it["id"], "group": group, "kind": it["kind"], "subkind": it["subkind"], "storey": it["storey"],
                  "cls": it["cls"], "obb": it["obb"], "z0": it["z0"], "z1": it["z1"],
                  "collide": site_extra.COLLIDES[it["kind"]] if group == "added" else True, "parts": it["parts"],
                  "side": {"x": side.x, "y": side.y, "yaw": side.yaw},
                  "pose": (figures.pose_of(it, scene_seed, clutter_seed) if it["kind"] in ("worker", "worker_low")
                           else None),
                  "wear": pbr.wear_of(scene_seed, clutter_seed, it["id"]), "meshes": meshes_of[id(it)]}
        if it["kind"] == "prop_field":
            record["prop_ids"] = page.field_prop_ids[it["id"]]
        items.append(record)
    counts = {g: collections.Counter(it["kind"] for it, group, _ in groups_of if group == g) for g in GROUP_PATHS}
    groups = {}
    for group, names in GROUP_KINDS.items():
        tr = clutter.KIND_TR if group == "browser" else site_extra.ADDED_TR
        kinds = {kind: {"path": f"{GROUP_PATHS[group]}/{kind}" if counts[group][kind] else None, "label": tr[kind],
                        "count": counts[group][kind],
                        "on": True if group == "browser" else kind in settings["added"]} for kind in names}
        groups[group] = {"path": GROUP_PATHS[group], "label": GROUP_TR[group],
                         "on": True if group == "browser" else bool(settings["added"]), "kinds": kinds}
    by_class = collections.Counter(it["cls"] for it, _, _ in groups_of)
    by_kind = collections.Counter(it["kind"] for it, _, _ in groups_of)
    return {
        "dataset": draw_record["dataset"], "draw": draw_record["draw"], "variant": _variant(settings),
        "scene_draw": scene_draw, "settings": settings,
        "layout": {"seed": page.layout.seed, "scene_seed": page.layout.scene_seed,
                   "density": scene_draw["clutter_density"], "first_id": page.first_id,
                   "per_storey": {str(k): rec for k, rec in page.layout.per_storey.items()},
                   "props": [[k, p.id, p.x, p.y, p.z0, p.z1] for k, p in page.props], "keep_out": page.keep_out},
        "items": items, "groups": groups,
        "dirt": {"label": site_extra.ADDED_TR["dirt"],
                 "meshes": {path: {"off": scene_usd.material_path(look.MATERIALS["slab"].set),
                                   "on": scene_usd.material_path(scene_usd.DIRT_NAMES[levels[slab]])}
                            for path, slab in slab_meshes.items()},
                 "default": settings["dirt"], "slabs": {str(slab): k for slab, k in levels.items()}},
        "looks": {"path": scene_usd.LOOKS_PATH, "set": scene_usd.LOOK_SET, "values": list(scene_usd.LOOKS)},
        "path_value": path_value,
        "counts": {"by_class": {c: by_class[c] for c in labels.CLASSES if by_class[c]},
                   "by_kind": {k: by_kind[k] for k in (*clutter.CLUTTER_KINDS, *site_extra.ADDED_KINDS) if by_kind[k]},
                   "items": len(items), "meshes": len(path_value), "triangles": triangles},
    }


def site_digest(path: str) -> dict:
    """The digest of a site layer file, read from its own layer through paths.check_allowed without composing (module
    docstring)."""
    layer = Sdf.Layer.FindOrOpen(paths.check_allowed(path))
    if layer is None:
        raise ValueError(f"{path}: not a USD layer")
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
                                 "host": host, "kind": spec.attributes["cmp:kind"].default, "value": host + 1}
    root = layer.GetPrimAtPath(SITE_PATH)
    if root is not None:
        visit(root)
    return dict(sorted(found.items()))
