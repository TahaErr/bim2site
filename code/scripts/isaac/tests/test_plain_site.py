"""M5 Task 19: the plain set's overlay layer (plain_site.py), design 5.10.

The plain set renders the realistic stage with the browser's own site-item parts, the boxes and cylinders that the
browser and the 2.5-D copy draw, in place of M3's models and figures, so that between the browser copy and the plain
set only the rendering differs. plain_site.write_layer writes, for one built draw, an overlay layer that hides every
site item's model or figure Xform and adds the item's browser parts as meshes at a sibling path, labelled with the
item's class, valued id + 1 and bound to the stage's site material of each part's key at the item's wear level. M3's
added kinds (site_extra.ADDED_KINDS) stay as the built stage holds them, hidden, and the layer leaves them alone.

The tests read draw c072_d05 of plan proto1213 as M5 built it (D:/isaac/out/m5/stages/gercekci-v2/c072_d05, read only:
its 12 browser items cover all eight kinds that the page places, and its 3 litter items are of an added kind) and
write layers only into pytest's tmp_path. The reference is the 2.5-D copy's own triangles of the draw
(scripts/samedata/sim25d/scene25d.build: 1704 clutter triangles); scripts/samedata/sim25d is appended to sys.path,
after scripts/isaac, so that it shadows no module of scripts/isaac. USD holds points as float32 (point3f), as the
browser's Float32Array does, so the reference corners are compared as float32 within 1e-6 m: a float32 step is 3.8e-6 m
from 32 to 64 m, where some of the draw's parts stand, and the reference's own float32 rounding is checked apart.
"""
from __future__ import annotations

import collections
import copy
import os
import sys

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade

import clutter
import labels
import m5_paths
import m5_stages
import meshes
import paths as P
import pbr
import scene_usd
import site_extra
import site_usd
from conftest import ISAAC_DIR, import_closure

SIM25D = os.path.join(os.path.dirname(ISAAC_DIR), "samedata", "sim25d")
if SIM25D not in sys.path:
    sys.path.append(SIM25D)                    # appended: scripts/isaac keeps its own modules first

import scene25d  # noqa: E402  (the 2.5-D copy's scene; it appends scripts/samedata itself)

PLAN, DATASET, DRAW = "proto1213", "gercekci-v2", "c072_d05"
PLAN_FILE = os.path.join(P.PROJECT, "work", "out", "samedata", "plans", PLAN + ".json")
BUILD_FILE = os.path.join(m5_paths.m5_folder("stages"), DATASET, DRAW, m5_stages.BUILD_NAME)
NEEDS_BUILD = pytest.mark.skipif(not (os.path.isfile(PLAN_FILE) and os.path.isfile(BUILD_FILE)),
                                 reason=f"plan {PLAN} or the M5 build of {DRAW} missing")
BROWSER = site_usd.GROUP_PATHS["browser"]
ADDED = site_usd.GROUP_PATHS["added"]
INVISIBLE = UsdGeom.Tokens.invisible


def plain_site():
    """The module under test, imported when a test runs, so that a missing module fails each test on its own."""
    import plain_site as module
    return module


@pytest.fixture(scope="module")
def plan_draw():
    """The draw record of DRAW in plan PLAN ({"key", "scene_draw", "storeys"}), read through plan.read_plan."""
    plan, _ = m5_stages.read_plan(PLAN)
    return copy.deepcopy(next(d for d in plan["draws"] if d["key"] == DRAW))


@pytest.fixture(scope="module")
def built(plan_draw):
    """m5_stages.load_built of DRAW from M5's stages root (read only)."""
    return m5_stages.load_built(DATASET, copy.deepcopy(plan_draw))


@pytest.fixture(scope="module")
def written(tmp_path_factory, built):
    """{"path", "record"}: plain_site.write_layer of the build into a new temp folder."""
    path = tmp_path_factory.mktemp("plain") / "plain.usda"
    record = plain_site().write_layer(str(path), built)
    return {"path": str(path), "record": record}


def composed(stage_path, layer_path=None) -> Usd.Stage:
    """An in-memory stage whose root layer sublayers layer_path, when given, over the draw stage stage_path, as a root
    layer of render_list composes an overlay over a draw stage."""
    stage = Usd.Stage.CreateInMemory()
    if layer_path is not None:
        stage.GetRootLayer().subLayerPaths.append(str(layer_path))
    stage.GetRootLayer().subLayerPaths.append(str(stage_path))
    return stage


def layer_meshes(path) -> dict:
    """{mesh path: {"points" (T, 3, 3) float32, "labels", "host", "part"}} of the Mesh specs that the layer at path
    defines, read from the layer itself (nothing composed); part is the index in the mesh's name Part_<j>."""
    layer = Sdf.Layer.FindOrOpen(str(path))
    found = {}

    def visit(spec_path):
        spec = layer.GetObjectAtPath(spec_path)
        if isinstance(spec, Sdf.PrimSpec) and not isinstance(spec, Sdf.PseudoRootSpec) and spec.typeName == "Mesh":
            attributes = spec.attributes
            name = spec_path.name
            assert name.startswith("Part_"), spec_path
            found[str(spec_path)] = {
                "points": np.array(attributes["points"].default, np.float32).reshape(-1, 3, 3),
                "labels": [str(t) for t in attributes[scene_usd.LABEL_ATTR].default],
                "host": attributes["cmp:host"].default, "part": int(name[len("Part_"):])}

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found


def model_paths(site: dict) -> list[str]:
    """The model or figure Xform of every browser item of site.json (a prop field's: one per prop), as site_usd
    writes them; items of the added kinds left out."""
    found = []
    for item in site["items"]:
        if item["kind"] in site_extra.ADDED_KINDS:
            continue
        ids = item["prop_ids"] if item["kind"] == "prop_field" else [item["id"]]
        found += [site_usd.item_path("browser", item["kind"], i) for i in ids]
    return found


@NEEDS_BUILD
def test_parts_equal_the_2p5d_copy(plan_draw, written):
    tris = scene25d.build(scene25d.load_package(), plan_draw)
    clutter_rows = tris.kind == scene25d.KIND_CLUTTER
    found = layer_meshes(written["path"])
    assert set(written["record"]["path_value"]) == set(found)
    by_value = collections.defaultdict(list)
    for path, mesh in found.items():
        by_value[mesh["host"] + 1].append((mesh["part"], path, mesh))
    assert sorted(by_value) == sorted(np.unique(tris.inst[clutter_rows]).tolist()) and len(by_value) == 12
    total = 0
    for value, group in sorted(by_value.items()):
        group.sort()
        assert [part for part, _, _ in group] == list(range(len(group))), value      # every part, in the page's order
        mine = np.concatenate([mesh["points"] for _, _, mesh in group]).astype(np.float64)
        rows = clutter_rows & (tris.inst == value)
        ref = tris.v[rows]
        assert mine.shape == ref.shape, value
        assert np.abs(mine - ref.astype(np.float32).astype(np.float64)).max() <= 1e-6, value
        # apart from that, the points differ from the reference's doubles by float32's rounding alone
        step = np.spacing(np.abs(ref).astype(np.float32)).astype(np.float64)
        assert np.all(np.abs(mine - ref) <= step / 2), value
        assert all(len(mesh["labels"]) == 1 for _, _, mesh in group), value     # one class label per mesh
        assert {labels.CODE[mesh["labels"][0]] for _, _, mesh in group} == set(tris.cls[rows].tolist()), value
        assert {written["record"]["path_value"][path] for _, path, _ in group} == {value}
        total += len(ref)
    assert total == int(clutter_rows.sum()) == 1704


@NEEDS_BUILD
def test_models_are_hidden(built, written):
    site = built["site"]["content"]
    record = written["record"]
    models = model_paths(site)
    assert len(models) == 12 and len(record["hidden"]) == 12 and set(record["hidden"]) == set(models)
    layer = Sdf.Layer.FindOrOpen(written["path"])
    assert list(layer.subLayerPaths) == [] and layer.GetPrimAtPath(ADDED) is None
    for path in models:                        # an over that only hides: no type, no child, no other opinion
        spec = layer.GetPrimAtPath(path)
        assert spec.specifier == Sdf.SpecifierOver and spec.typeName == "", path
        assert list(spec.attributes.keys()) == ["visibility"] and spec.attributes["visibility"].default == INVISIBLE
        assert not spec.nameChildren and not spec.relationships and list(spec.ListInfoKeys()) == ["specifier"]
    site_meshes = set(site["path_value"])
    browser_meshes = {path for path in site_meshes if path.startswith(BROWSER + "/")}
    added_meshes = site_meshes - browser_meshes
    assert browser_meshes and added_meshes and all(path.startswith(ADDED + "/") for path in added_meshes)
    assert all(any(path.startswith(model + "/") for model in models) for path in browser_meshes)
    for flavour in ("inset", "flat"):          # the one layer serves the flat and the inset stage
        before = composed(built[flavour]["usd"])
        after = composed(built[flavour]["usd"], written["path"])

        def seen(stage, path):
            return UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility()

        for path in models + sorted(browser_meshes):
            assert seen(before, path) == UsdGeom.Tokens.inherited and seen(after, path) == INVISIBLE, (flavour, path)
        for path in added_meshes:              # still hidden by their scopes, untouched by the layer
            assert seen(before, path) == seen(after, path) == INVISIBLE, (flavour, path)
        for path in record["path_value"]:
            assert after.GetPrimAtPath(path).IsA(UsdGeom.Mesh) and seen(after, path) == UsdGeom.Tokens.inherited
            assert not before.GetPrimAtPath(path)
        changed = {str(prim.GetPath()) for prim in before.Traverse()
                   if UsdGeom.Imageable(prim).ComputeVisibility() != seen(after, prim.GetPath())}
        assert changed == set(models) | browser_meshes, flavour         # nothing else of the stage changes


@NEEDS_BUILD
def test_labels_and_values(plan_draw, built, written):
    site = built["site"]["content"]
    record = written["record"]
    values = m5_stages.path_value(built)
    seeds = plan_draw["scene_draw"]["seeds"]
    expected = {}                              # mesh path: (value, class, material, model Xform)
    for item in site["items"]:
        if item["kind"] in site_extra.ADDED_KINDS:
            continue
        for j, part in enumerate(item["parts"]):
            xform_id = item["prop_ids"][j // clutter.PROP_PARTS] if item["kind"] == "prop_field" else item["id"]
            wear = pbr.wear_of(seeds["geometry"], seeds["clutter"], xform_id)
            path = f"{BROWSER}/{item['kind']}/Plain_{xform_id:05d}/Part_{j:03d}"
            expected[path] = (xform_id + 1, item["cls"], f"{site_usd.SITE_LOOKS}/{part['mat']}_v{wear}",
                              site_usd.item_path("browser", item["kind"], xform_id))
    assert record["path_value"] == {path: entry[0] for path, entry in expected.items()}
    assert len(expected) == 112 and not set(record["path_value"]) & set(values)     # new prims only
    merged = {**values, **record["path_value"]}                                     # as the plain label passes merge
    assert len(merged) == len(values) + len(record["path_value"])
    stage = composed(built["inset"]["usd"], written["path"])
    assert stage.GetPrimAtPath(scene_usd.LOOKS_PATH).GetVariantSets().GetVariantSelection(
        scene_usd.LOOK_SET) == "realistic"
    for path, (value, cls, material, model) in expected.items():
        prim = stage.GetPrimAtPath(path)
        assert prim.IsA(UsdGeom.Mesh) and scene_usd.class_label(prim) == [cls], path
        assert prim.GetAttribute("cmp:host").Get() + 1 == value
        parent = prim.GetParent()
        assert parent.IsA(UsdGeom.Xform) and str(parent.GetParent().GetPath()) == model.rsplit("/", 1)[0]
        assert not scene_usd.class_label(parent) and not scene_usd.class_label(parent.GetParent())
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        assert bound and str(bound.GetPath()) == material, path
        replaced = {p: v for p, v in values.items() if p.startswith(model + "/")}   # the hidden model's meshes
        assert replaced and set(replaced.values()) == {value}, path
        assert all(p.endswith("_v" + material.rsplit("_v", 1)[1]) for p in replaced), path
    visible = {str(prim.GetPath()) for prim in stage.Traverse()
               if prim.IsA(UsdGeom.Mesh) and scene_usd.class_label(prim) and str(prim.GetPath()).startswith(
                   site_usd.SITE_PATH + "/") and UsdGeom.Imageable(prim).ComputeVisibility() != INVISIBLE}
    assert visible == set(expected)            # the site shows the browser's parts and nothing of M3's models
    assert record["counts"]["meshes"] == 112 and record["counts"]["items"] == 12
    assert record["skipped"] == {"litter": 3}


def test_plain_set_stays_readable():
    # the plain set left the render sets on the user's decision of 13 Dec 2026 (design 5.12 (1); M5 Task 25): it stays
    # readable as a record, its name and folders M5's, while m5_paths.SETS holds varied, single and even
    assert m5_paths.SETS == ("varied", "single", "even") and "plain" not in m5_paths.SETS
    assert m5_paths.LABEL_PASSES == ("flat", "tie")
    for name in m5_paths.SETS + ("plain",):
        assert m5_paths.check_name(name) == name
    folder = m5_paths.m5_folder("layers", "plain", DRAW)
    assert folder == os.path.join("D:/isaac/out", "m5", "layers", "plain", DRAW)


def test_cylinder_follows_the_page():
    S = plain_site()
    # an upright cylinder at yaw 0 is meshes.bar_mesh's bar: the same points, normals and st
    upright = {"shape": "cyl", "cx": 40.3, "cy": 27.1, "cz": 1.25, "sx": 0.3, "sy": 0.3, "sz": 0.5, "yaw": 0.0,
               "mat": "plastic_black", "axis": "z"}
    mine, bar = S.part_mesh(upright), meshes.bar_mesh(40.3, 27.1, 1.0, 1.5, 0.3)
    assert np.array_equal(mine.points, bar.points)
    np.testing.assert_allclose(mine.normals, bar.normals, atol=1e-6)
    np.testing.assert_allclose(mine.st, bar.st, atol=1e-6)
    # a turned upright one and lying ones keep the page's corners (scene25d.clutter_cylinder) exactly, as float32
    for axis, yaw, sizes in (("z", 0.7, (0.3, 0.3, 0.5)), ("u", -2.1, (0.9, 0.12, 0.12)), ("u", 0.0, (0.6, 0.5, 0.5))):
        part = {**upright, "axis": axis, "yaw": yaw, "sx": sizes[0], "sy": sizes[1], "sz": sizes[2]}
        mesh = S.part_mesh(part)
        assert mesh.points.dtype == np.float32 and len(mesh.points) == 96
        assert np.array_equal(mesh.points.reshape(-1, 3, 3), scene25d.clutter_cylinder(part).astype(np.float32))
        n = mesh.normals.astype(np.float64)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-6)
        along = (np.array([0.0, 0.0, 1.0]) if axis == "z" else np.array([np.cos(yaw), np.sin(yaw), 0.0]))
        rel = mesh.points.astype(np.float64) - np.array([part["cx"], part["cy"], part["cz"]])
        side = np.abs(n @ along) < 1e-6        # side normals stand at right angles to the axis and point away from it
        cap = np.abs(np.abs(n @ along) - 1.0) < 1e-6
        assert side.sum() == 48 and cap.sum() == 48
        radial = rel[side] - np.outer(rel[side] @ along, along)
        assert np.all(np.einsum("ij,ij->i", radial, n[side]) > 0)
        assert np.all(np.sign(rel[cap] @ along) == np.sign(n[cap] @ along))
    box = {"shape": "box", "cx": 20.0, "cy": 30.0, "cz": 0.4, "sx": 1.2, "sy": 0.8, "sz": 0.8, "yaw": 0.3,
           "mat": "pallet", "axis": None}
    assert all(np.array_equal(a, b) for a, b in zip(S.part_mesh(box), meshes.box_mesh(20.0, 30.0, 0.4, 1.2, 0.8, 0.8,
                                                                                      0.3, "instanced")))


def test_entries_of_prop_fields_and_added_kinds():
    S = plain_site()
    part = {"shape": "box", "cx": 1.0, "cy": 2.0, "cz": 0.5, "sx": 0.1, "sy": 0.1, "sz": 1.0, "yaw": 0.0,
            "mat": "steel_blue", "axis": None}
    field = {"id": 5, "group": "browser", "kind": "prop_field", "subkind": None, "storey": 1, "cls": "prop",
             "parts": [dict(part, cz=0.1 * j) for j in range(12)], "prop_ids": [9, 10, 11]}
    worker = {"id": 6, "group": "browser", "kind": "worker", "subkind": None, "storey": 1, "cls": "worker",
              "parts": [part, part]}
    litter = {"id": 7, "group": "added", "kind": "litter", "subkind": None, "storey": 1, "cls": "material",
              "parts": [part]}
    found = S.entries({"items": [field, worker, litter]})
    assert [e["id"] for e in found] == [9, 10, 11, 6]       # the kinds in clutter's order, each by id
    assert [[j for j, _ in e["parts"]] for e in found] == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11], [0, 1]]
    ids = scene25d.clutter_part_ids(field, {5: [9, 10, 11]})    # the 2.5-D copy's ids of the field's parts
    assert [e["id"] for e in found[:3] for _ in e["parts"]] == ids
    assert [e["model"] for e in found] == [site_usd.item_path("browser", "prop_field", i) for i in (9, 10, 11)] + [
        site_usd.item_path("browser", "worker", 6)]
    assert found[3]["plain"] == f"{BROWSER}/worker/Plain_00006" and found[3]["value"] == 7
    for bad in ({**field, "prop_ids": [9, 10]}, {**worker, "group": "added"}, {**worker, "cls": "material"},
                {**litter, "kind": "crane"}):
        with pytest.raises(ValueError):
            S.entries({"items": [bad]})


@NEEDS_BUILD
def test_refusals_write_nothing(tmp_path, built, written):
    S = plain_site()
    with pytest.raises(FileExistsError, match="rename"):
        S.write_layer(written["path"], built)
    with open(written["path"], "rb") as f:
        assert P.sha256(f.read()) == written["record"]["layer"]["sha256"]
    with pytest.raises(ValueError, match=r"\.usda"):
        S.write_layer(str(tmp_path / "plain.usdc"), built)
    with pytest.raises(PermissionError):
        S.write_layer(os.path.join(P.PROJECT, "docs", "plain.usda"), built)
    lost = copy.deepcopy(built)                # a browser item that site.json no longer names: its model stays shown
    lost["site"]["content"]["items"] = [it for it in lost["site"]["content"]["items"] if it["kind"] != "bucket"]
    with pytest.raises(ValueError, match=f"draw {DRAW}: the site meshes .*bucket.* lie under no site item"):
        S.write_layer(str(tmp_path / "lost.usda"), lost)
    worn = copy.deepcopy(built)                # a part whose key the stage defines at no item's wear level of its own
    item = next(it for it in worn["site"]["content"]["items"] if it["kind"] == "debris")
    wear = next(p for p in built["site"]["content"]["path_value"] if f"/Item_{item['id']:05d}/" in p).rsplit("_v", 1)[1]
    defined = {p.rsplit("/", 1)[1] for p in built["site"]["content"]["path_value"]}   # every site material <key>_v<k>
    item["parts"][0]["mat"] = next(key for key in clutter.MATS if f"{key}_v{wear}" not in defined)
    with pytest.raises(ValueError, match=f"draw {DRAW}: the stage defines no material {site_usd.SITE_LOOKS}/"):
        S.write_layer(str(tmp_path / "worn.usda"), worn)
    assert sorted(os.listdir(tmp_path)) == []


@NEEDS_BUILD
def test_same_build_same_bytes(tmp_path, built, written):
    S = plain_site()
    again = S.write_layer(str(tmp_path / "plain.usda"), built)
    with open(written["path"], "rb") as f, open(tmp_path / "plain.usda", "rb") as g:
        first, second = f.read(), g.read()
    assert first == second and b"\r" not in first and P.posix(str(tmp_path)).encode() not in first
    assert again["layer"]["path"] == P.posix(str(tmp_path / "plain.usda"))
    assert {**again, "layer": None} == {**written["record"], "layer": None}
    assert again["layer"]["sha256"] == P.sha256(first) and again["code"] == P.code_hashes(*S.CODE_FILES)


def test_code_files_are_the_import_closure():
    S = plain_site()
    assert S.CODE_FILES[0] == "plain_site.py" and len(S.CODE_FILES) == len(set(S.CODE_FILES))
    assert set(S.CODE_FILES) == import_closure("plain_site.py")
