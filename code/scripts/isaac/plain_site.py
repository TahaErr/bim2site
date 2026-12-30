"""The plain set's overlay layer (M5 Task 19, design 5.10): the browser's own site-item parts in place of M3's models
and figures.

The plain set renders a draw's realistic stage with the boxes and cylinders that the browser and the 2.5-D copy draw
for each site item, labelled with the item's class and instance value, in place of M3's models and figures, without
sky, material or people variety; its colour is encode.post_rgb's at the plan's exposure (post_m5). Between the browser
copy and the plain set only the rendering differs. Its colour pass opens [plain layer, inset stage], and its own two
label passes open [plain layer, flat stage] and [plain layer, inset stage] (render_list), so the one layer serves the
flat and the inset stage.

write_layer(out_path, built) writes the overlay layer of one draw, an .usda without sublayers, for a build that
m5_stages.load_built has read back. For each site item of site.json that the browser places (group "browser", a kind
of clutter.CLUTTER_KINDS), and for each prop of a prop field, which site_usd gives an Xform and an id of its own
(site.json's prop_ids, one per clutter.PROP_PARTS parts), the layer
- hides the item's model or figure Xform, site_usd.item_path("browser", kind, id): an over with visibility "invisible"
  and nothing else, so that every mesh under it computes invisible;
- defines the Xform plain_path(kind, id), Plain_<id, 5 digits> beside it, holding one Mesh per browser part of the
  item, Part_<j, 3 digits> with j the part's index in the item's parts, in the scene's axes: a box by meshes.box_mesh
  at the part's centre, sizes and yaw with the instanced uv rule, as the 2.5-D copy draws it, and a cylinder by
  cylinder_mesh. The parts are site.json's, which site_usd.write_site recorded from the items of clutter.page_layout,
  the generator's call without a vehicle disc that scene25d makes too: clutter.frame_parts' world centres and yaws. M3's
  models are built in an item's own frame and taken to the world by shapes.to_world; a part needs no such step.
Each Mesh has the points, faceVertexCounts 3, faceVertexIndices 0 to n - 1, faceVarying normals and primvars:st, its
extent, doubleSided, subdivisionScheme none and orientation rightHanded, the class label of the item's cls
(scene_usd.apply_class_label; no Xform carries a label), cmp:host (Int: the Xform's id), cmp:kind, cmp:subkind and
cmp:group as site_usd gives its site meshes, and the binding of the stage's site material of the part's key at the
item's wear level, site_usd.SITE_LOOKS/<mat>_v<k> with k = pbr.wear_of(scene seed, clutter seed, id), which the stage's
look (realistic) defines. A part's value in inst.png is its Xform's id + 1, the value of the item's model meshes. Items
of site_extra.ADDED_KINDS are left alone: the built stages keep them as hidden scopes, and the browser never draws
them.

Cylinders. The page draws a cylinder as three.js's unit bar (meshes._UNIT_BAR, CylinderGeometry(0.5, 0.5, 1, 8, 1))
under compose(position (cx, cz, -cy), R_y(yaw), scale (sx, sz, sy)), or, lying along the yaw (axis "u"), R_y(yaw)
R_z(-pi/2) and scale (sz, sx, sy) (app.js buildClutter; three.js (x, y, z) is the scene's (x, z, -y)). cylinder_mesh
computes the corners with the 2.5-D copy's expression (scene25d.clutter_cylinder, the geometry of m4_checks.page_bar),
so that its float32 points are the 2.5-D copy's corners taken to float32. meshes.bar_mesh draws an upright bar that is
never turned, the same cylinder only for an upright part at yaw 0, while the page turns its unit bar by each part's
yaw. The normals are the unit bar's under the inverse transpose of the scale and the turn. st is what the browser's
instanced shader gives a cylinder (materials.js boxUvInstanced with BOXUV_CYL), in metres: on the side (the unit bar's
|normal y| < 0.5) the arc length u pi d round the bar, d the first scale, and the height z, and on a cap the box rule
of meshes on the world normal ("instanced"), which box_mesh gives a box's faces too.

Checks. Before anything is written, write_layer refuses an out_path that is not an .usda (ValueError), a place that
paths.check_writable refuses (PermissionError) and an existing out_path (FileExistsError with the rename instruction);
and, naming the draw (ValueError): a site item that is neither of a browser kind in the group "browser" nor of an
added kind, a cls other than clutter.KIND_CLS of the item's kind, a prop field whose prop ids do not cover its parts,
an id given twice or outside 0 to site_usd.MAX_VALUE - 1, a part that is neither a box nor a cylinder of axis "z" or
"u", a model Xform that the inset stage lacks, a model whose meshes in m5_stages.path_value(built) are missing or hold
another value than id + 1 or another wear level than pbr.wear_of's, a browser site mesh outside every model Xform that
the layer hides, a plain path that the stage holds already, and a material that the stage does not define.

The layer is authored through an in-memory stage whose root layer sublayers it over the inset stage (read through
paths.check_allowed), with the edit target on the layer: the stage's prims and materials are checked as they compose,
and the layer holds overs for the stage's prims that it touches and definitions for its own. Its text (Sdf's
ExportToString, LF) names no file, so the same build gives the same bytes in any folder; it is written new through
paths.write_new after paths.make_folder, and never saved.

Interface:
    FORMAT = "m5-plain/1", LAYER_SUFFIX = ".usda", PLAIN_PREFIX = "Plain_", PART_PREFIX = "Part_", CODE_FILES.
    plain_path(kind, xform_id) -> str: the plain Xform beside site_usd.item_path("browser", kind, xform_id).
    cylinder_mesh(part) -> meshes.Mesh and part_mesh(part) -> meshes.Mesh: a part's triangles in the scene's axes,
        points, normals and st float32 (part: a part record of clutter.frame_parts).
    entries(site) -> list[dict]: the Xforms that the layer touches, {"id", "item" (site.json's record), "kind", "cls",
        "parts" [(j, part)], "model", "plain", "value"}, the kinds in clutter.CLUTTER_KINDS order and each kind by id.
    write_layer(out_path, built) -> dict: the record {"format", "dataset", "draw", "layer" {"path", "sha256", "bytes"},
        "stage" {"path", "sha256"} (the inset stage it was checked against), "site" {"manifest", "manifest_sha256"},
        "build" {"path", "sha256"}, "items" [{"id", "item", "kind", "subkind", "cls", "storey", "value", "wear",
        "model", "plain", "parts"}], "hidden" [model Xform paths], "skipped" {added kind: items},
        "meshes" {mesh path: {"id", "part", "shape", "material", "triangles"}}, "path_value" {mesh path: value},
        "counts" {"items", "hidden", "meshes", "triangles", "by_class", "by_kind"}, "code", "versions"}.
The module runs in the project environment (usd-core).
"""
from __future__ import annotations

import collections
import importlib.metadata
import math
import os
import platform

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

import clutter
import m5_stages
import meshes
import paths
import pbr
import scene_usd
import site_extra
import site_usd

FORMAT = "m5-plain/1"                          # the record's format
LAYER_SUFFIX = ".usda"                         # the layer is text
PLAIN_PREFIX = "Plain_"                        # the plain Xform beside an item's Item_<id>: Plain_<id, 5 digits>
PART_PREFIX = "Part_"                          # a part's Mesh under it: Part_<j, 3 digits>
SHAPES = {("box", None): "box", ("cyl", "z"): "cyl_z", ("cyl", "u"): "cyl_u"}     # a part's shape and axis
# plain_site.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("plain_site.py", "m5_stages.py", "clutter.py", "meshes.py", "paths.py", "pbr.py", "scene_usd.py",
              "site_extra.py", "site_usd.py", "draw_usd.py", "m5_paths.py", "parts.py", "render_frames.py",
              "scene_pkg.py", "states.py", "jsnum.py", "labels.py", "inset.py", "look.py", "figures.py", "shapes.py",
              "site_models.py", "isaac_app.py", "frame_ref.py", "camera.py")


def plain_path(kind: str, xform_id: int) -> str:
    """The plain Xform of the site Xform xform_id of kind: Plain_<id, 5 digits> beside site_usd.item_path("browser",
    kind, xform_id) under the kind's scope."""
    return f"{site_usd.GROUP_PATHS['browser']}/{kind}/{PLAIN_PREFIX}{xform_id:05d}"


def _shape(part: dict) -> str:
    """The part's shape of SHAPES ("box", "cyl_z" or "cyl_u"); ValueError for another shape or axis."""
    shape = SHAPES.get((part.get("shape"), part.get("axis")))
    if shape is None:
        raise ValueError(f"a browser part of shape {part.get('shape')!r} and axis {part.get('axis')!r}: expected a "
                         f"box or a cylinder of axis 'z' or 'u'")
    return shape


def cylinder_mesh(part: dict) -> meshes.Mesh:
    """A clutter cylinder as app.js buildClutter draws it (module docstring), 32 triangles in the unit bar's index
    order: the corners by scene25d.clutter_cylinder's expression, the normals by the inverse transpose of the scale and
    the turn, st by the browser's instanced shader for cylinders; float32."""
    position, normal, uv, index = meshes._UNIT_BAR
    base = position.astype(np.float64)[index]
    yaw = float(part.get("yaw") or 0.0)
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])          # about three.js's y (the scene's z)
    if part["axis"] == "u":
        lie = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # about three.js's z by -pi/2
        size = (part["sz"], part["sx"], part["sy"])
        m = turn @ lie @ np.diag((part["sz"], part["sx"], part["sy"]))
        rotation = turn @ lie
    else:
        size = (part["sx"], part["sz"], part["sy"])
        m = turn @ np.diag((part["sx"], part["sz"], part["sy"]))
        rotation = turn
    three = base @ m.T + np.array([part["cx"], part["cz"], -part["cy"]])
    points = np.column_stack((three[:, 0], -three[:, 2], three[:, 1]))
    unit = normal.astype(np.float64)[index]
    n = (unit / np.asarray(size, np.float64)) @ rotation.T
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    normals = np.column_stack((n[:, 0], -n[:, 2], n[:, 1]))
    side = np.abs(unit[:, 1]) < 0.5
    st = np.empty((len(points), 2))
    st[side, 0] = uv[index, 0].astype(np.float64)[side] * math.pi * size[0]
    st[side, 1] = points[side, 2]
    for i in np.flatnonzero(~side):           # a cap: the box rule on its world normal
        a, b = meshes._PLANES[meshes._uv_axis(normals[i], "instanced")]
        st[i] = points[i, a], points[i, b]
    return meshes.Mesh(*(np.ascontiguousarray(v, np.float32) for v in (points, normals, st)))


def part_mesh(part: dict) -> meshes.Mesh:
    """A browser part's triangles in the scene's axes, float32: a box by meshes.box_mesh (its centre, sizes and yaw,
    the instanced uv rule), a cylinder by cylinder_mesh; ValueError for another shape."""
    if _shape(part) == "box":
        return meshes.box_mesh(part["cx"], part["cy"], part["cz"], part["sx"], part["sy"], part["sz"],
                               float(part.get("yaw") or 0.0), "instanced")
    return cylinder_mesh(part)


def _id(value, what: str) -> int:
    """value when it is an int (not a bool) from 0 to site_usd.MAX_VALUE - 1, so that id + 1 fits inst.png;
    ValueError naming what otherwise."""
    if type(value) is not int or not 0 <= value < site_usd.MAX_VALUE:
        raise ValueError(f"{what}: the id {value!r} is not a whole number from 0 to {site_usd.MAX_VALUE - 1}")
    return value


def entries(site: dict) -> list[dict]:
    """The Xforms of site.json's content site that the layer touches (module docstring), in the kinds' order of
    clutter.CLUTTER_KINDS and by id within a kind; items of site_extra.ADDED_KINDS are left out. ValueError for an item
    of another group or kind, a cls that is not its kind's, a prop field whose prop ids do not cover its parts, an id
    outside 0 to site_usd.MAX_VALUE - 1 or given twice."""
    found = []
    for item in site["items"]:
        kind, ident = item.get("kind"), item.get("id")
        if kind in site_extra.ADDED_KINDS:
            continue
        if item.get("group") != "browser" or kind not in clutter.CLUTTER_KINDS:
            raise ValueError(f"site item {ident!r}: a {kind!r} item of the group {item.get('group')!r} is neither of a "
                             f"kind that the browser places nor of an added kind")
        if item.get("cls") != clutter.KIND_CLS[kind]:
            raise ValueError(f"site item {ident!r}: the class {item.get('cls')!r} is not {clutter.KIND_CLS[kind]!r}, "
                             f"the class of its kind {kind}")
        parts = list(enumerate(item["parts"]))
        if kind == "prop_field":
            ids, n = item.get("prop_ids"), math.ceil(len(parts) / clutter.PROP_PARTS)
            if not isinstance(ids, list) or len(ids) != n:
                raise ValueError(f"site item {ident!r}: a prop field of {len(parts)} parts needs {n} prop ids, not "
                                 f"{ids!r}")
            own = [(ids[k], parts[k * clutter.PROP_PARTS:(k + 1) * clutter.PROP_PARTS]) for k in range(n)]
        else:
            own = [(ident, parts)]
        for xform_id, its in own:
            _id(xform_id, f"site item {ident!r}")
            found.append({"id": xform_id, "item": item, "kind": kind, "cls": item["cls"], "parts": its,
                          "model": site_usd.item_path("browser", kind, xform_id), "plain": plain_path(kind, xform_id),
                          "value": xform_id + 1})
    twice = sorted(k for k, n in collections.Counter(e["id"] for e in found).items() if n > 1)
    if twice:
        raise ValueError(f"the site ids {', '.join(map(str, twice[:5]))} are given to more than one Xform")
    return sorted(found, key=lambda e: (clutter.CLUTTER_KINDS.index(e["kind"]), e["id"]))


def _plain_mesh(stage: Usd.Stage, path: str, mesh: meshes.Mesh, entry: dict, material: UsdShade.Material) -> None:
    """A plain Mesh at path (module docstring) of a part's mesh, labelled and bound as its entry gives."""
    t = Sdf.ValueTypeNames
    n = len(mesh.points)
    usd = UsdGeom.Mesh.Define(stage, path)
    usd.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh.points))
    usd.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(n // 3, 3, dtype=np.int32)))
    usd.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(n, dtype=np.int32)))
    usd.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(mesh.normals))
    usd.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.PrimvarsAPI(usd).CreatePrimvar("st", t.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray.FromNumpy(mesh.st))
    usd.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    usd.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    usd.CreateDoubleSidedAttr(True)
    usd.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([mesh.points.min(axis=0), mesh.points.max(axis=0)])))
    prim = usd.GetPrim()
    scene_usd.apply_class_label(prim, entry["cls"])
    prim.CreateAttribute("cmp:host", t.Int).Set(int(entry["id"]))
    prim.CreateAttribute("cmp:kind", t.Token).Set(entry["kind"])
    prim.CreateAttribute("cmp:subkind", t.Token).Set(entry["item"].get("subkind") or "")
    prim.CreateAttribute("cmp:group", t.Token).Set("browser")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def _check_models(key: str, found: list[dict], values: dict, wears: dict) -> None:
    """ValueError naming the draw key unless every entry's model Xform holds meshes in values (m5_stages.path_value)
    whose values are its id + 1 and whose names end in _v<its wear level>, and every browser site mesh of values lies
    under one of the entries' model Xforms."""
    by_parent = collections.defaultdict(dict)
    for path, value in values.items():
        by_parent[path.rsplit("/", 1)[0]][path] = value
    for e in found:
        own = by_parent.get(e["model"], {})
        if not own:
            raise ValueError(f"draw {key}: the stage holds no labelled mesh of the model {e['model']}")
        bad = sorted(path for path, value in own.items() if value != e["value"]
                     or not path.endswith(f"_v{wears[e['id']]}"))
        if bad:
            raise ValueError(f"draw {key}: the model meshes {', '.join(bad[:5])} do not hold the value {e['value']} "
                             f"and the wear level {wears[e['id']]} of their site item {e['id']}")
    models = {e["model"] for e in found}
    browser = site_usd.GROUP_PATHS["browser"] + "/"
    left = sorted(path for path in values if path.startswith(browser) and path.rsplit("/", 1)[0] not in models)
    if left:
        raise ValueError(f"draw {key}: the site meshes {', '.join(left[:5])} lie under no site item of site.json, so "
                         f"the plain layer would leave them shown")


def write_layer(out_path, built) -> dict:
    """Write the plain set's overlay layer of the build built (m5_stages.load_built's) as the new file out_path and
    return its record (module docstring). Every refusal comes before anything is written."""
    out_path = os.path.abspath(os.fspath(out_path))
    shown = paths.posix(out_path)
    if os.path.splitext(out_path)[1] != LAYER_SUFFIX:
        raise ValueError(f"{shown}: the plain layer is written as text, an {LAYER_SUFFIX} file")
    if os.path.lexists(paths.check_writable(out_path)):
        raise FileExistsError(f"{shown} exists; {paths.rename_text(shown)}")
    key = built["draw"]
    site = built["site"]["content"]
    try:
        found = entries(site)
    except ValueError as error:
        raise ValueError(f"draw {key}: {error}") from None
    seeds = built["plan_draw"]["scene_draw"]["seeds"]
    wears = {e["id"]: pbr.wear_of(seeds["geometry"], seeds["clutter"], e["id"]) for e in found}
    values = m5_stages.path_value(built)
    _check_models(key, found, values, wears)
    overlay = Sdf.Layer.CreateAnonymous(LAYER_SUFFIX)
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths.append(overlay.identifier)
    stage.GetRootLayer().subLayerPaths.append(paths.posix(paths.check_allowed(built["inset"]["usd"])))
    stage.SetEditTarget(Usd.EditTarget(overlay))
    materials, path_value, mesh_records, items = {}, {}, {}, []
    by_class, by_kind, triangles = collections.Counter(), collections.Counter(), 0
    for e in found:
        model = stage.GetPrimAtPath(e["model"])
        if not (model and model.IsA(UsdGeom.Xform)):
            raise ValueError(f"draw {key}: the inset stage holds no model Xform {e['model']} of site item {e['id']}")
        if stage.GetPrimAtPath(e["plain"]):
            raise ValueError(f"draw {key}: the inset stage already holds {e['plain']}")
        UsdGeom.Imageable(model).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        UsdGeom.Xform.Define(stage, e["plain"])
        for j, part in e["parts"]:
            try:
                shape, mesh = _shape(part), part_mesh(part)
            except ValueError as error:
                raise ValueError(f"draw {key}: site item {e['id']}, part {j}: {error}") from None
            material_path = f"{site_usd.SITE_LOOKS}/{part['mat']}_v{wears[e['id']]}"
            if material_path not in materials:
                material = UsdShade.Material(stage.GetPrimAtPath(material_path))
                if not material:
                    raise ValueError(f"draw {key}: the stage defines no material {material_path} for part {j} of site "
                                     f"item {e['id']}")
                materials[material_path] = material
            path = f"{e['plain']}/{PART_PREFIX}{j:03d}"
            _plain_mesh(stage, path, mesh, e, materials[material_path])
            path_value[path] = e["value"]
            mesh_records[path] = {"id": e["id"], "part": j, "shape": shape, "material": material_path,
                                  "triangles": len(mesh.points) // 3}
            triangles += len(mesh.points) // 3
            by_class[e["cls"]] += 1
        by_kind[e["kind"]] += 1
        items.append({"id": e["id"], "item": e["item"]["id"], "kind": e["kind"], "subkind": e["item"].get("subkind"),
                      "cls": e["cls"], "storey": e["item"].get("storey"), "value": e["value"], "wear": wears[e["id"]],
                      "model": e["model"], "plain": e["plain"], "parts": len(e["parts"])})
    data = overlay.ExportToString().encode("utf-8")
    paths.make_folder(os.path.dirname(out_path))
    paths.write_new(out_path, data)
    skipped = collections.Counter(item["kind"] for item in site["items"] if item.get("kind") in site_extra.ADDED_KINDS)
    return {"format": FORMAT, "dataset": built["dataset"], "draw": key,
            "layer": {"path": shown, "sha256": paths.sha256(data), "bytes": len(data)},
            "stage": {"path": built["inset"]["usd"], "sha256": built["inset"]["usd_sha256"]},
            "site": {"manifest": built["site"]["path"], "manifest_sha256": built["site"]["sha256"]},
            "build": {"path": built["build"]["path"], "sha256": built["build"]["sha256"]},
            "items": items, "hidden": [e["model"] for e in found],
            "skipped": {kind: skipped[kind] for kind in site_extra.ADDED_KINDS if skipped[kind]},
            "meshes": mesh_records, "path_value": path_value,
            "counts": {"items": len(found), "hidden": len(found), "meshes": len(path_value), "triangles": triangles,
                       "by_class": dict(sorted(by_class.items())),
                       "by_kind": {kind: by_kind[kind] for kind in clutter.CLUTTER_KINDS if by_kind[kind]}},
            "code": paths.code_hashes(*CODE_FILES),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "usd-core": importlib.metadata.version("usd-core")}}
