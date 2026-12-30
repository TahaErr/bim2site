"""M5 Task 24: the no-site layer (nosite.py), design 5.12.

Every view is rendered with and without site content. Site content is the browser's site items, which site_usd writes
under /World/Site/Browser in one Xform scope per kind with items: material stacks and workers, the classes material
(11) and worker (12). nosite.write_layer writes, for one built draw, an overlay layer without sublayers whose overs set
only visibility "invisible" on each of those kind scopes, so that every site item computes invisible while the building
and its construction elements keep their visibility, the standing shores (class 9) among them. M3's added kinds
(site_extra.ADDED_KINDS) stay as the built stage holds them, hidden by their own scopes. The same layer serves the inset
and the flat stage: flat_nosite opens [nosite, flat stage], tie_nosite and the no-site colour sets the inset stage. The
layer authors no label and no value, and it refuses a kind scope that a stage lacks and a site mesh that no hidden
scope covers.

The tests read draw c052_d09 of plan proto1213 as M5 built it (D:/isaac/out/m5/stages/gercekci-v2/c052_d09, read only)
and write layers and stage files only into pytest's tmp_path. Its 27 browser items cover all eight kinds that the page
places (79 meshes: 50 material and 29 worker), its 16 items of M3's added kinds cover all five (65 meshes, hidden), and
each of its stages shows 1544 shores (class 9), 248 panels and 979 formwork parts beside the elements. These counts
were read from the build by hand, apart from nosite.py.
"""
from __future__ import annotations

import collections
import copy
import os

import pytest
from pxr import Sdf, Usd, UsdGeom

import m5_paths
import m5_stages
import paths as P
import scene_usd
import site_usd
from conftest import import_closure

PLAN, DATASET, DRAW = "proto1213", "gercekci-v2", "c052_d09"
PLAN_FILE = os.path.join(P.PROJECT, "work", "out", "samedata", "plans", PLAN + ".json")
BUILD_FILE = os.path.join(m5_paths.m5_folder("stages"), DATASET, DRAW, m5_stages.BUILD_NAME)
NEEDS_BUILD = pytest.mark.skipif(not (os.path.isfile(PLAN_FILE) and os.path.isfile(BUILD_FILE)),
                                 reason=f"plan {PLAN} or the M5 build of {DRAW} missing")
BROWSER, ADDED = "/World/Site/Browser", "/World/Site/Added"     # site_usd's group scopes
INVISIBLE, INHERITED = UsdGeom.Tokens.invisible, UsdGeom.Tokens.inherited
FLAVOURS = ("inset", "flat")
SITE_CLASSES = ("material", "worker")          # design 5.12: the classes 11 and 12 of site content
# the draw's browser items by kind, in clutter.CLUTTER_KINDS order (it holds no prop field), and its added items
BROWSER_ITEMS = {"panel_stack": 5, "material_stack": 8, "timber_stack": 3, "worker": 4, "wheelbarrow": 2, "bucket": 1,
                 "debris": 3, "cable_reel": 1}
ADDED_ITEMS = {"ladder": 1, "barrier": 1, "cone": 4, "litter": 8, "worker_low": 2}
SCOPES = [f"{BROWSER}/{kind}" for kind in BROWSER_ITEMS]
# the meshes that each of the draw's stages shows without the layer, by class
SHOWN = {"beam": 291, "column": 140, "formwork": 979, "ground": 1, "material": 50, "panel": 248, "prop": 1544,
         "slab": 5, "stair": 75, "wall": 2, "worker": 29}


def nosite():
    """The module under test, imported when a test runs, so that a missing module fails each test on its own."""
    import nosite as module
    return module


@pytest.fixture(scope="module")
def built():
    """m5_stages.load_built of DRAW from M5's stages root (read only), with its plan draw of PLAN."""
    plan, _ = m5_stages.read_plan(PLAN)
    plan_draw = copy.deepcopy(next(d for d in plan["draws"] if d["key"] == DRAW))
    return m5_stages.load_built(DATASET, plan_draw)


@pytest.fixture(scope="module")
def written(tmp_path_factory, built):
    """{"path", "record"}: nosite.write_layer of the build into a new temp folder."""
    path = tmp_path_factory.mktemp("nosite") / "nosite.usda"
    record = nosite().write_layer(str(path), built)
    return {"path": str(path), "record": record}


def composed(stage_path, layer_path=None) -> Usd.Stage:
    """An in-memory stage whose root layer sublayers layer_path, when given, over the draw stage stage_path, as a root
    layer of render_list composes an overlay over a draw stage."""
    stage = Usd.Stage.CreateInMemory()
    if layer_path is not None:
        stage.GetRootLayer().subLayerPaths.append(str(layer_path))
    stage.GetRootLayer().subLayerPaths.append(str(stage_path))
    return stage


def seen(stage, path) -> str:
    """The computed visibility of the prim at path."""
    return UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility()


def visibilities(stage) -> dict:
    """{prim path: computed visibility} of every imageable prim of the stage."""
    return {str(prim.GetPath()): UsdGeom.Imageable(prim).ComputeVisibility() for prim in stage.Traverse()
            if prim.IsA(UsdGeom.Imageable)}


def mesh_classes(stage) -> dict:
    """{mesh path: its class labels joined by commas} of every mesh of the stage."""
    return {str(prim.GetPath()): ",".join(scene_usd.class_label(prim)) for prim in stage.Traverse()
            if prim.IsA(UsdGeom.Mesh)}


def shown_by_class(stage) -> dict:
    """The meshes of the stage that compute visible, counted by class."""
    shown = collections.Counter(cls for path, cls in mesh_classes(stage).items() if seen(stage, path) == INHERITED)
    return dict(sorted(shown.items()))


def under(paths, scopes) -> set:
    """The paths of paths that are one of scopes or lie under one."""
    return {path for path in paths if any(path == scope or path.startswith(scope + "/") for scope in scopes)}


def tags(stage) -> dict:
    """{prim path: (its applied schemas, {name: value} of its semantics and cmp attributes)} of every prim of the stage
    that has either, values as text."""
    found = {}
    for prim in stage.Traverse():
        values = {attr.GetName(): str(attr.Get()) for attr in prim.GetAttributes()
                  if attr.GetName().startswith(("semantics:", "cmp:"))}
        schemas = tuple(prim.GetAppliedSchemas())
        if values or schemas:
            found[str(prim.GetPath())] = (schemas, values)
    return found


def define(layer, path, type_name, labels=None) -> None:
    """A prim of type_name defined at path in layer (overs above it), with the class labels given."""
    spec = Sdf.CreatePrimInLayer(layer, path)
    spec.specifier = Sdf.SpecifierDef
    spec.typeName = type_name
    if labels is not None:
        Sdf.AttributeSpec(spec, scene_usd.LABEL_ATTR, Sdf.ValueTypeNames.TokenArray).default = labels


def show(layer, path) -> None:
    """An over at path in layer whose visibility is "inherited"."""
    spec = Sdf.CreatePrimInLayer(layer, path)
    Sdf.AttributeSpec(spec, "visibility", Sdf.ValueTypeNames.Token).default = INHERITED


def stage_file(path, below, *edits) -> str:
    """A stage file written at path through Sdf's Export: it sublayers the stage file below, when given, and holds
    what each edit (a function of the layer) authors; returns path as a string."""
    layer = Sdf.Layer.CreateAnonymous(".usda")
    if below is not None:
        layer.subLayerPaths.append(str(below))
    for edit in edits:
        edit(layer)
    assert layer.Export(str(path))
    return str(path)


@NEEDS_BUILD
def test_hides_every_site_item_in_both_stages(built, written):
    record = written["record"]
    assert record["hidden"] == SCOPES and record["kinds"] == list(BROWSER_ITEMS)
    assert record["added"] == ADDED_ITEMS      # left to the scopes that hide them already
    assert record["counts"] == {"scopes": 8, "items": 27, "meshes": 79, "by_class": {"material": 50, "worker": 29},
                                "by_kind": BROWSER_ITEMS}
    items = [it for it in built["site"]["content"]["items"] if it["kind"] in BROWSER_ITEMS]
    assert len(items) == 27 and sum(len(it["meshes"]) for it in items) == 79
    for flavour in FLAVOURS:                   # the one layer serves the inset and the flat stage
        before = composed(built[flavour]["usd"])
        after = composed(built[flavour]["usd"], written["path"])
        for item in items:                     # each item's Xform and meshes: shown before, hidden after
            for path in [site_usd.item_path("browser", item["kind"], item["id"]), *item["meshes"]]:
                assert seen(before, path) == INHERITED and seen(after, path) == INVISIBLE, (flavour, path)
        site_meshes = [path for path in mesh_classes(after) if path.startswith("/World/Site/")]
        assert len(site_meshes) == 79 + 65, flavour      # the added kinds' 65 meshes among them, hidden already
        assert all(seen(after, path) == INVISIBLE for path in site_meshes), flavour
        assert shown_by_class(before) == SHOWN, flavour
        assert shown_by_class(after) == {cls: n for cls, n in SHOWN.items() if cls not in SITE_CLASSES}, flavour


@NEEDS_BUILD
def test_structure_stays_visible(built, written):
    for flavour in FLAVOURS:
        before_stage = composed(built[flavour]["usd"])
        before = visibilities(before_stage)
        after = visibilities(composed(built[flavour]["usd"], written["path"]))
        assert set(after) == set(before), flavour        # the layer adds no prim and removes none
        changed = {path for path in before if after[path] != before[path]}
        assert changed == under(before, SCOPES) and len(changed) == 8 + 27 + 79, flavour   # the scopes, items, meshes
        classes = mesh_classes(before_stage)
        kept = {path for path, cls in classes.items() if cls not in SITE_CLASSES and before[path] == INHERITED}
        assert len(kept) == sum(n for cls, n in SHOWN.items() if cls not in SITE_CLASSES) == 3285, flavour
        assert all(after[path] == INHERITED for path in kept), flavour     # every other visible mesh stays visible
        assert sum(1 for path in kept if classes[path] == "prop") == 1544, flavour     # the standing shores among them
        hidden_before = {path for path in classes if before[path] == INVISIBLE}
        assert all(after[path] == INVISIBLE for path in hidden_before), flavour      # and every hidden one hidden


@NEEDS_BUILD
def test_refuses_an_uncovered_site_mesh(tmp_path, built):
    S = nosite()
    out = tmp_path / "out"
    stray = copy.deepcopy(built)               # a mesh under the browser group outside every kind scope, flat only
    stray["flat"]["usd"] = stage_file(tmp_path / "stray_flat.usda", built["flat"]["usd"],
                                      lambda layer: define(layer, f"{BROWSER}/Stray", "Mesh"))
    with pytest.raises(ValueError, match=f"draw {DRAW}: .*flat stage.*{BROWSER}/Stray"):
        S.write_layer(str(out / "stray.usda"), stray)
    outside = copy.deepcopy(built)             # a material mesh outside the site
    outside["inset"]["usd"] = stage_file(tmp_path / "outside.usda", built["inset"]["usd"],
                                         lambda layer: define(layer, "/World/Stray", "Mesh", ["material"]))
    with pytest.raises(ValueError, match=f"draw {DRAW}: .*inset stage.*/World/Stray"):
        S.write_layer(str(out / "outside.usda"), outside)
    left = copy.deepcopy(built)                # site.json leaves out the bucket, whose meshes the stages still hold
    content = left["site"]["content"]
    content["items"] = [it for it in content["items"] if it["kind"] != "bucket"]
    content["groups"]["browser"]["kinds"]["bucket"].update(path=None, count=0)
    bucket = next(it for it in built["site"]["content"]["items"] if it["kind"] == "bucket")
    with pytest.raises(ValueError, match=f"draw {DRAW}: .*inset stage.*{BROWSER}/bucket/Item_{bucket['id']:05d}/"):
        S.write_layer(str(out / "left.usda"), left)
    added = copy.deepcopy(built)               # a stage that shows an added kind's scope
    added["inset"]["usd"] = stage_file(tmp_path / "added.usda", built["inset"]["usd"],
                                       lambda layer: show(layer, f"{ADDED}/litter"))
    with pytest.raises(ValueError, match=f"draw {DRAW}: .*inset stage.*{ADDED}/litter/Item_"):
        S.write_layer(str(out / "added.usda"), added)
    assert not out.exists()                    # every refusal comes before anything is written


@NEEDS_BUILD
def test_refuses_a_missing_scope(tmp_path, built):
    S = nosite()
    out = tmp_path / "out"
    named = copy.deepcopy(built)               # site.json names a prop field, whose scope the stages lack
    content = named["site"]["content"]
    content["items"].append({"id": 4000, "group": "browser", "kind": "prop_field", "subkind": None, "storey": 1,
                             "cls": "prop", "parts": [], "prop_ids": []})
    content["groups"]["browser"]["kinds"]["prop_field"].update(path=f"{BROWSER}/prop_field", count=1)
    with pytest.raises(ValueError, match=f"draw {DRAW}: the inset stage holds no kind scope {BROWSER}/prop_field"):
        S.write_layer(str(out / "named.usda"), named)
    bare = copy.deepcopy(built)                # a flat stage without the site
    bare["flat"]["usd"] = stage_file(tmp_path / "bare.usda", None, lambda layer: define(layer, "/World", "Xform"))
    with pytest.raises(ValueError, match=f"draw {DRAW}: the flat stage holds no kind scope {BROWSER}/panel_stack"):
        S.write_layer(str(out / "bare.usda"), bare)
    assert not out.exists()


@NEEDS_BUILD
def test_refuses_an_existing_or_misplaced_layer(tmp_path, built, written):
    S = nosite()
    with pytest.raises(FileExistsError, match="rename"):
        S.write_layer(written["path"], built)
    with open(written["path"], "rb") as f:
        assert P.sha256(f.read()) == written["record"]["layer"]["sha256"]
    with pytest.raises(ValueError, match=r"\.usda"):
        S.write_layer(str(tmp_path / "nosite.usdc"), built)
    with pytest.raises(PermissionError):
        S.write_layer(os.path.join(P.PROJECT, "docs", "nosite.usda"), built)
    assert sorted(os.listdir(tmp_path)) == []


@NEEDS_BUILD
def test_no_label_or_value_authored(built, written):
    layer = Sdf.Layer.FindOrOpen(written["path"])
    specs = []
    layer.Traverse(Sdf.Path.absoluteRootPath, lambda path: specs.append(layer.GetObjectAtPath(path)))
    prims = [s for s in specs if isinstance(s, Sdf.PrimSpec) and s.path != Sdf.Path.absoluteRootPath]
    assert {str(s.path) for s in prims} == {"/World", "/World/Site", BROWSER, *SCOPES}
    for spec in prims:                         # overs only: no type, schema, relationship, variant or arc
        assert spec.specifier == Sdf.SpecifierOver and spec.typeName == "", spec.path
        assert list(spec.ListInfoKeys()) == ["specifier"] and not spec.relationships, spec.path
        assert not spec.variantSets and dict(spec.variantSelections) == {}, spec.path
    attributes = [s for s in specs if isinstance(s, Sdf.AttributeSpec)]
    assert sorted(str(a.path) for a in attributes) == sorted(f"{scope}.visibility" for scope in SCOPES)
    assert all(a.default == INVISIBLE for a in attributes)
    assert "path_value" not in written["record"]   # render_list reads a record's path_value as prims its layer adds
    for flavour in FLAVOURS:                   # composed, every label, schema and value stays as the stage has it
        before = tags(composed(built[flavour]["usd"]))
        assert sum(scene_usd.LABEL_ATTR in values for _, values in before.values()) == 3850, flavour   # every mesh
        assert before == tags(composed(built[flavour]["usd"], written["path"])), flavour


@NEEDS_BUILD
def test_layer_has_no_sublayers(tmp_path, built, written):
    layer = Sdf.Layer.FindOrOpen(written["path"])
    assert list(layer.subLayerPaths) == [] and list(layer.pseudoRoot.ListInfoKeys()) == []
    with open(written["path"], "rb") as f:
        data = f.read()
    assert b"@" not in data and b"\r" not in data      # it names no file of any kind, and its lines end in LF
    again = nosite().write_layer(str(tmp_path / "nosite.usda"), built)
    with open(tmp_path / "nosite.usda", "rb") as f:
        assert f.read() == data                # the same build gives the same bytes in any folder
    assert {**again, "layer": None} == {**written["record"], "layer": None}
    assert again["layer"] == {"path": P.posix(str(tmp_path / "nosite.usda")), "sha256": P.sha256(data),
                              "bytes": len(data)}
    assert written["record"]["stages"] == {flavour: {"path": built[flavour]["usd"],
                                                     "sha256": built[flavour]["usd_sha256"]} for flavour in FLAVOURS}


def test_scopes_follow_site_usd():
    S = nosite()
    items = [{"id": 7, "group": "browser", "kind": "worker"}, {"id": 3, "group": "browser", "kind": "panel_stack"},
             {"id": 4, "group": "browser", "kind": "panel_stack"}, {"id": 9, "group": "added", "kind": "litter"}]
    kinds = {"prop_field": {"path": None}, "panel_stack": {"path": f"{BROWSER}/panel_stack"},
             "worker": {"path": f"{BROWSER}/worker"}, "bucket": {"path": None}}
    assert S.scopes({"items": items, "groups": {"browser": {"kinds": kinds}}}) == [
        {"kind": "panel_stack", "scope": f"{BROWSER}/panel_stack", "items": 2},      # in clutter's order of kinds
        {"kind": "worker", "scope": f"{BROWSER}/worker", "items": 1}]
    for extra, pattern in (({"id": 5, "group": "added", "kind": "bucket"}, "neither of a kind"),
                           ({"id": 5, "group": "browser", "kind": "crane"}, "neither of a kind")):
        with pytest.raises(ValueError, match=pattern):
            S.scopes({"items": items + [extra], "groups": {"browser": {"kinds": kinds}}})
    for kind, path in (("bucket", f"{BROWSER}/bucket"),                # a scope for a kind without items
                       ("worker", None),                               # no scope for a kind with items
                       ("worker", f"{ADDED}/worker")):                 # a scope elsewhere
        with pytest.raises(ValueError, match=f"browser kind {kind} the scope"):
            S.scopes({"items": items, "groups": {"browser": {"kinds": {**kinds, kind: {"path": path}}}}})


def test_code_files_are_the_import_closure():
    S = nosite()
    assert S.CODE_FILES[0] == "nosite.py" and len(S.CODE_FILES) == len(set(S.CODE_FILES))
    assert set(S.CODE_FILES) == import_closure("nosite.py")
